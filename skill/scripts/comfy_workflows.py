#!/usr/bin/env python3
"""Pure-Python ComfyUI API workflow builders for active MiniMax H3, Qwen-Image 2.1, Anima, WAI-Illustrious, NoobAI-XL, LTX-2.5, and Wan 2.2 models.

Supported model families (all node class_types & input schemas verified directly against
upstream ComfyUI core nodes and Comfy-Org/workflow_templates):
  - Image models:
      * Anima Aesthetic v1.1 BF16                        (2B Anime DiT + Qwen3-0.6B, hybrid natural-language + Danbooru T2I / I2I / Inpaint + Model-only LoRAs)
      * WAI-NSFW-Illustrious v17 FP16                    (Anime SDXL T2I / I2I / Masked Inpaint + Full UNet+CLIP LoRAs)
      * NoobAI-XL V-Pred 1.0 FP16                        (Anime SDXL T2I / I2I / Masked Inpaint + Full UNet+CLIP LoRAs)
      * Qwen-Image 2.1 Turbo BF16 & Uncensored Omni BF16 (T2I / Native Edit + Model-only LoRAs)
  - Video models:
      * LTX-2.5 Uncensored v1.1 FP8                      (Two-stage T2V / I2V + synced audio + Tiled VAE, up to 20s / 481 frames)
      * Wan 2.2 14B MoE                                  (Full FP16 I2V; 20-step full-quality & 4-step LightX2V fast mode + bundled anime/NSFW LoRA presets)

Zero third-party dependencies so `--self-test` runs offline anywhere.
"""
from __future__ import annotations

import math
import secrets
import struct
import zlib
from typing import Any, Optional

# Qwen-Image 2.1 (SFW Turbo BF16 & Uncensored Omni BF16 + 4-step Turbo LoRA; shared Qwen3-VL-8B INT8 + VAE)
DEFAULT_QWEN_IMAGE_UNET = "qwen_image_2.1_turbo_bf16.safetensors"
DEFAULT_QWEN_IMAGE_UNC_UNET = "chatrlabs_qwen_image21_step90000_bf16.safetensors"
DEFAULT_QWEN_IMAGE_UNC_LORA = "chatrlabs-omni-turbo-4step-fp32.safetensors"
DEFAULT_QWEN_IMAGE_CLIP = "qwen3vl_8b_int8_convrot.safetensors"
DEFAULT_QWEN_IMAGE_VAE = "qwen_image_2.1_vae_bf16.safetensors"

# Anima Aesthetic v1.1 (2B Cosmos-Predict2 anime DiT + Qwen3-0.6B + Qwen-Image VAE)
DEFAULT_ANIMA_UNET = "anima-aesthetic-v1.1.safetensors"
DEFAULT_ANIMA_CLIP = "qwen_3_06b_base.safetensors"
DEFAULT_ANIMA_VAE = "qwen_image_vae.safetensors"
DEFAULT_ANIMA_NEGATIVE = (
    "worst quality, low quality, artist name, blurry, jpeg artifacts, chromatic aberration, "
    "photo, photorealistic, cosplay, 3d, censor"
)

# WAI-NSFW-Illustrious v17 (Anime SDXL full FP16 checkpoint)
DEFAULT_ILLUSTRIOUS_CKPT = "waiIllustriousSDXL_v170.safetensors"
DEFAULT_ILLUSTRIOUS_QUALITY_PREFIX = "masterpiece, best quality, amazing quality, very aesthetic, absurdres"
DEFAULT_ILLUSTRIOUS_NEGATIVE = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, "
    "cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, "
    "username, blurry, bad feet, ugly, duplicate, morbid, mutilated, censor"
)

# NoobAI-XL V-Pred 1.0 (Anime SDXL flagship)
DEFAULT_NOOBAI_CKPT = "NoobAI-XL-Vpred-v1.0.safetensors"
DEFAULT_NOOBAI_QUALITY_PREFIX = "masterpiece, best quality, amazing quality, very aesthetic, absurdres"
DEFAULT_NOOBAI_NEGATIVE = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, "
    "cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, "
    "username, blurry, bad feet, ugly, duplicate, morbid, mutilated, censor"
)

# LTX-2.5 Uncensored v1.1 FP8_scaled (public ungated, synced audio + Eros10/DMD/IC-LoRA baked-in)
DEFAULT_LTX25_UPSCALER = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
DEFAULT_LTX25_NEGATIVE = "pc game, console game, video game, cartoon, childish, ugly"
DEFAULT_LTX25_UNC_UNET = "ltx25_uncensored_v1.1-fp8_scaled.safetensors"
DEFAULT_LTX25_UNC_CLIP = "gemma4_12b_ltx25_uncensored-int8.safetensors"
DEFAULT_LTX25_UNC_VIDEO_VAE = "ltx25_uncensored_video_vae.safetensors"
DEFAULT_LTX25_UNC_AUDIO_VAE = "ltx25_uncensored_audio_vae.safetensors"

# Wan 2.2 14B MoE I2V Full FP16 + optional LightX2V 4-step fast LoRA pair
DEFAULT_WAN22_I2V_HIGH_FP16 = "wan2.2_i2v_high_noise_14B_fp16.safetensors"
DEFAULT_WAN22_I2V_LOW_FP16 = "wan2.2_i2v_low_noise_14B_fp16.safetensors"
DEFAULT_WAN22_CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
DEFAULT_WAN22_VAE = "wan_2.1_vae.safetensors"
DEFAULT_WAN22_I2V_LORA_HIGH = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
DEFAULT_WAN22_I2V_LORA_LOW = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
DEFAULT_WAN22_NSFW_LORA_HIGH = "DR34ML4Y_I2V_14B_HIGH_V2.safetensors"
DEFAULT_WAN22_NSFW_LORA_LOW = "DR34ML4Y_I2V_14B_LOW_V2.safetensors"
DEFAULT_WAN22_ANIME_LORA_LOW = "wan2.2_i2v_animestyle_v2_low.safetensors"
WAN22_LORA_PRESETS: dict[str, tuple[dict[str, Any], ...]] = {
    "nsfw": (
        {"name": DEFAULT_WAN22_NSFW_LORA_HIGH, "strength_model": 0.85, "strength_clip": 0.85, "target": "high"},
        {"name": DEFAULT_WAN22_NSFW_LORA_LOW, "strength_model": 0.75, "strength_clip": 0.75, "target": "low"},
    ),
    "anime": (
        {"name": DEFAULT_WAN22_ANIME_LORA_LOW, "strength_model": 0.9, "strength_clip": 0.9, "target": "low"},
    ),
    "anime_nsfw": (
        {"name": DEFAULT_WAN22_NSFW_LORA_HIGH, "strength_model": 0.85, "strength_clip": 0.85, "target": "high"},
        {"name": DEFAULT_WAN22_NSFW_LORA_LOW, "strength_model": 0.75, "strength_clip": 0.75, "target": "low"},
        {"name": DEFAULT_WAN22_ANIME_LORA_LOW, "strength_model": 0.85, "strength_clip": 0.85, "target": "low"},
    ),
}
DEFAULT_WAN22_ANIME_NEGATIVE_SUFFIX = "realistic, photorealistic, photograph, 3d render, live action"
DEFAULT_WAN22_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

_IMAGE_SIZE_PRESETS: dict[str, tuple[int, int]] = {
    "square": (1024, 1024),
    "1:1": (1024, 1024),
    "landscape": (1280, 768),
    "16:9": (1344, 768),
    "portrait": (768, 1280),
    "9:16": (768, 1344),
    "3:4": (896, 1152),
    "4:3": (1152, 896),
    "2:3": (832, 1216),
    "3:2": (1216, 832),
}

# Video aspect presets: separate from ~1 MP image presets so passing "3:4" or "9:16"
# to a video model never silently inflates 3D attention to 896x1152 / 768x1344.
_VIDEO_720_SIZE_PRESETS: dict[str, tuple[int, int]] = {
    "square": (896, 896),
    "1:1": (896, 896),
    "landscape": (1280, 720),
    "16:9": (1280, 720),
    "portrait": (720, 1280),
    "9:16": (720, 1280),
    "3:4": (768, 1024),
    "4:3": (1024, 768),
    "2:3": (768, 1152),
    "3:2": (1152, 768),
}

_VIDEO_480_SIZE_PRESETS: dict[str, tuple[int, int]] = {
    "square": (640, 640),
    "1:1": (640, 640),
    "landscape": (832, 480),
    "16:9": (832, 480),
    "portrait": (480, 832),
    "9:16": (480, 832),
    "3:4": (576, 768),
    "4:3": (768, 576),
    "2:3": (512, 768),
    "3:2": (768, 512),
}

_SIZE_PRESETS: dict[str, tuple[int, int]] = {"auto": (1024, 1024), **_IMAGE_SIZE_PRESETS}
SIZE_PRESET_PROFILES: dict[str, dict[str, tuple[int, int]]] = {
    "image": _IMAGE_SIZE_PRESETS,
    "video_720": _VIDEO_720_SIZE_PRESETS,
    "video_480": _VIDEO_480_SIZE_PRESETS,
    "h3_video": {**_VIDEO_720_SIZE_PRESETS, "landscape": (1344, 768), "16:9": (1344, 768),
                 "portrait": (768, 1344), "9:16": (768, 1344), "square": (1024, 1024), "1:1": (1024, 1024)},
    "h3_image": {k: (2*w, 2*h) for k, (w, h) in _IMAGE_SIZE_PRESETS.items()},
}


def align_multiple(value: int, step: int, *, minimum: int, maximum: int) -> int:
    """Clamp and snap an integer dimension down to a multiple of `step`."""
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
    preset_profile: str = "image",
    strict_bounds: bool = False,
) -> tuple[int, int]:
    """Parse OpenAI-style `WxH` or aspect preset (`3:4`, `portrait`, `16:9`) into aligned dimensions.

    When `strict_bounds=True`, explicit dimensions outside `[minimum, maximum]` raise ValueError
    instead of silently clamping (preventing e.g. 3840x2160 from being squashed into 2048x2048).
    """
    presets = SIZE_PRESET_PROFILES.get(preset_profile, _IMAGE_SIZE_PRESETS)
    valid_preset_list = "auto, 1:1, 3:4, 4:3, 2:3, 3:2, 9:16, 16:9, portrait, landscape"
    w, h = default
    explicit_dims = False
    if size:
        s = str(size).strip().lower()
        if s == "auto":
            w, h = default
        elif s in presets:
            w, h = presets[s]
        elif "x" in s:
            parts = s.split("x", 1)
            try:
                w = int(parts[0].strip())
                h = int(parts[1].strip())
            except ValueError as exc:
                raise ValueError(
                    f"invalid size {size!r}; expected WIDTHxHEIGHT within {minimum}..{maximum} "
                    f"or preset ({valid_preset_list})"
                ) from exc
            explicit_dims = True
        else:
            hd_example = (
                f"{maximum}x{align_multiple(int(round(maximum * 9 / 16)), step, minimum=minimum, maximum=maximum)}"
            )
            raise ValueError(
                f"unsupported size {size!r}; expected WIDTHxHEIGHT within {minimum}..{maximum} per side "
                f"(e.g. {hd_example}) or preset ({valid_preset_list})"
            )
    if width is not None:
        w = int(width)
        explicit_dims = True
    if height is not None:
        h = int(height)
        explicit_dims = True
    if strict_bounds and explicit_dims:
        if w < minimum or w > maximum or h < minimum or h > maximum:
            hd_example = (
                f"{maximum}x{align_multiple(int(round(maximum * 9 / 16)), step, minimum=minimum, maximum=maximum)}"
            )
            raise ValueError(
                f"requested size {w}x{h} is outside supported bounds {minimum}..{maximum} per side "
                f"(step {step}; aspect-preserving HD example: {hd_example})"
            )
    return (
        align_multiple(w, step, minimum=minimum, maximum=maximum),
        align_multiple(h, step, minimum=minimum, maximum=maximum),
    )


def keyframe_size_for_video(video_w: int, video_h: int) -> tuple[int, int]:
    """Compute an aspect-matched ~1 MP (1024x1024 area) resolution for Step-1 T2I -> I2V keyframe generation."""
    vw = max(256, int(video_w))
    vh = max(256, int(video_h))
    scale = math.sqrt((1024.0 * 1024.0) / float(vw * vh))
    kw = align_multiple(int(round(vw * scale)), 64, minimum=640, maximum=1536)
    kh = align_multiple(int(round(vh * scale)), 64, minimum=640, maximum=1536)
    return kw, kh


def resolve_seed(seed: Optional[int]) -> int:
    """Normalize caller seed or generate a fresh positive 48-bit seed."""
    if seed is None or int(seed) < 0:
        return secrets.randbelow((1 << 48) - 1) + 1
    return int(seed) & ((1 << 53) - 1)


def align_ltx_frames(frames: Optional[int], duration_sec: float, fps: int) -> int:
    """Align LTX-2.5 frame count to 8*k + 1 up to official 20s @ 24fps ceiling [25, 481]."""
    raw = int(frames) if frames is not None and int(frames) > 0 else int(round(duration_sec * fps)) + 1
    raw = max(25, min(481, raw))
    k = max(3, round((raw - 1) / 8))
    return min(481, k * 8 + 1)


def align_wan_frames(frames: Optional[int], duration_sec: float, fps: int = 16) -> int:
    """Align Wan 2.2 frame count to 4*k + 1 within safe single-clip bounds [17, 161] (1s..10s @ 16fps)."""
    raw = int(frames) if frames is not None and int(frames) > 0 else int(round(duration_sec * fps)) + 1
    raw = max(17, min(161, raw))
    k = max(4, round((raw - 1) / 4))
    return min(161, k * 4 + 1)


def normalize_loras(raw_loras: Any) -> list[dict[str, Any]]:
    """Validate and sanitize optional LoRA specs (`[{"name": "foo.safetensors", "strength": 0.8, "target": "both"}]`).

    Rejects path traversal, absolute paths, and non-.safetensors extensions.
    """
    if not raw_loras:
        return []
    if isinstance(raw_loras, str):
        items: list[Any] = [p.strip() for p in raw_loras.split(",") if p.strip()]
    elif isinstance(raw_loras, list):
        items = raw_loras
    else:
        raise ValueError("loras must be a list of objects or comma-separated strings")

    if len(items) > 6:
        raise ValueError("at most 6 LoRAs may be stacked per request")

    cleaned: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, str):
            # Format: "name.safetensors" or "name.safetensors:0.8" or "name.safetensors:0.8:high"
            parts = item.split(":")
            if len(parts) > 3:
                raise ValueError(f"invalid LoRA spec (unexpected ':'): {item!r}")
            raw_name = parts[0]
            strength = float(parts[1]) if len(parts) >= 2 and parts[1].strip() else 1.0
            target = parts[2].strip().lower() if len(parts) >= 3 and parts[2].strip() else "both"
            strength_clip = strength
        elif isinstance(item, dict):
            raw_name = str(item.get("name") or item.get("lora_name") or "")
            raw_sm = item.get("strength", item.get("strength_model", 1.0))
            if isinstance(raw_sm, bool):
                raise ValueError(f"invalid boolean LoRA strength: {item!r}")
            strength = float(raw_sm)
            raw_sc = item.get("strength_clip", strength)
            if isinstance(raw_sc, bool):
                raise ValueError(f"invalid boolean LoRA strength_clip: {item!r}")
            strength_clip = float(raw_sc)
            target = str(item.get("target") or "both").strip().lower()
        else:
            raise ValueError(f"unsupported LoRA entry: {item!r}")

        norm = raw_name.replace("\\", "/").strip()
        if not norm:
            raise ValueError("LoRA name must not be empty")
        if (
            norm.startswith("/")
            or ":" in norm
            or any(ord(c) < 32 for c in norm)
            or any(seg in ("", ".", "..") for seg in norm.split("/"))
        ):
            raise ValueError(f"invalid LoRA path (traversal forbidden): {raw_name!r}")
        if not norm.lower().endswith(".safetensors"):
            raise ValueError(f"only .safetensors LoRA files are allowed: {raw_name!r}")
        if not (math.isfinite(strength) and math.isfinite(strength_clip)):
            raise ValueError(f"LoRA strength must be finite (got {strength!r}, {strength_clip!r})")
        if target not in ("both", "high", "low", "model", "clip"):
            raise ValueError(f"invalid LoRA target {target!r} (expected both|high|low|model|clip)")

        cleaned.append(
            {
                "name": norm,
                "strength_model": max(-3.0, min(3.0, strength)),
                "strength_clip": max(-3.0, min(3.0, strength_clip)),
                "target": target,
            }
        )
    return cleaned


def _chain_model_only_loras(
    wf: dict[str, Any],
    model_ref: list[Any],
    loras: list[dict[str, Any]],
    *,
    id_prefix: str,
    branch: str = "both",
) -> list[Any]:
    cur = model_ref
    for idx, spec in enumerate(loras):
        target = spec.get("target", "both")
        if branch == "both":
            if target in ("high", "low"):
                raise ValueError(
                    f"LoRA target {target!r} is only supported on dual-expert Wan 2.2 video workflows"
                )
            if target == "clip":
                raise ValueError(
                    "LoRA target 'clip' is not supported on UNET-only workflows (expected model|both)"
                )
        else:
            if target == "clip":
                raise ValueError(
                    "Wan 2.2 video LoRAs only target diffusion model weights (both|high|low|model)"
                )
            if target not in ("both", "model", branch):
                continue
        nid = f"{id_prefix}_{idx}"
        wf[nid] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": cur,
                "lora_name": spec["name"],
                "strength_model": spec["strength_model"],
            },
        }
        cur = [nid, 0]
    return cur


def _chain_full_loras(
    wf: dict[str, Any],
    model_ref: list[Any],
    clip_ref: list[Any],
    loras: list[dict[str, Any]],
    *,
    id_prefix: str,
) -> tuple[list[Any], list[Any]]:
    cur_m, cur_c = model_ref, clip_ref
    for idx, spec in enumerate(loras):
        target = spec.get("target", "both")
        if target in ("high", "low"):
            raise ValueError(
                f"LoRA target {target!r} is only supported on dual-expert Wan 2.2 video workflows"
            )
        sm = 0.0 if target == "clip" else spec["strength_model"]
        sc = 0.0 if target == "model" else spec["strength_clip"]
        nid = f"{id_prefix}_{idx}"
        wf[nid] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": cur_m,
                "clip": cur_c,
                "lora_name": spec["name"],
                "strength_model": sm,
                "strength_clip": sc,
            },
        }
        cur_m, cur_c = [nid, 0], [nid, 1]
    return cur_m, cur_c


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
    """Decompress 8/16-bit GrayAlpha (4) or RGBA (6) PNG scanlines and check if any pixel is non-opaque."""
    if bit_depth not in (8, 16) or color_type not in (4, 6) or width <= 0 or height <= 0:
        return None
    if width * height > 64_000_000:
        return None
    sample_bytes = 2 if bit_depth == 16 else 1
    bpp = (2 if color_type == 4 else 4) * sample_bytes
    stride = width * bpp
    expected_len = height * (1 + stride)
    try:
        decomp = zlib.decompressobj()
        raw = decomp.decompress(idat_bytes, expected_len + 1)
    except zlib.error:
        return None
    if len(raw) != expected_len or decomp.unconsumed_tail:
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
        elif ftype == 1:
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            return None

        if sample_bytes == 1:
            for idx in range(bpp - 1, stride, bpp):
                if cur[idx] < 255:
                    return True
        else:
            for idx in range(bpp - 2, stride, bpp):
                if cur[idx] != 255 or cur[idx + 1] != 255:
                    return True
        prev = cur
    return False


def png_has_alpha(data: bytes) -> bool:
    """Return True iff PNG carries actual transparent pixels (alpha < max or non-opaque tRNS)."""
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
        if pos + 12 + length > len(data):
            break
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


def _attach_edit_mask(
    wf: dict[str, Any],
    latent_ref: list[Any],
    mask_filename: Optional[str],
    mask_from_alpha: bool,
) -> list[Any]:
    if not mask_filename:
        return latent_ref
    wf["22"] = {"class_type": "LoadImage", "inputs": {"image": mask_filename}}
    if mask_from_alpha:
        mask_ref: list[Any] = ["22", 1]
    else:
        wf["23"] = {"class_type": "ImageToMask", "inputs": {"image": ["22", 0], "channel": "red"}}
        mask_ref = ["23", 0]
    wf["24"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": latent_ref, "mask": mask_ref}}
    return ["24", 0]


# ==============================================================================
# 1b. Qwen-Image 2.1 (SFW Turbo BF16 & Uncensored Omni BF16 + 4-step Turbo LoRA)
# ==============================================================================

def build_qwen_image_t2i_workflow(
    prompt: str,
    *,
    width: int = 1024,
    height: int = 1024,
    batch_size: int = 1,
    steps: int = 8,
    cfg: float = 1.0,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    loras: Optional[list[dict[str, Any]]] = None,
    unet_name: str = DEFAULT_QWEN_IMAGE_UNET,
    clip_name: str = DEFAULT_QWEN_IMAGE_CLIP,
    vae_name: str = DEFAULT_QWEN_IMAGE_VAE,
    uncensored: bool = False,
    filename_prefix: str = "api_qwen_image_t2i",
) -> tuple[dict[str, Any], int]:
    """Build ComfyUI core API workflow for Qwen-Image 2.1 T2I (native TextEncodeQwenImage21 + ModelSamplingFlux)."""
    used_seed = resolve_seed(seed)
    w = align_multiple(width, 32, minimum=256, maximum=2048)
    h = align_multiple(height, 32, minimum=256, maximum=2048)
    n = max(1, min(4, int(batch_size)))
    st = max(1, min(60, int(steps)))
    cfg_val = max(0.5, min(15.0, float(cfg)))

    eff_unet = unet_name
    eff_loras = list(normalize_loras(loras))
    if uncensored and unet_name == DEFAULT_QWEN_IMAGE_UNET:
        eff_unet = DEFAULT_QWEN_IMAGE_UNC_UNET
    if uncensored and st <= 8 and not any(item["name"] == DEFAULT_QWEN_IMAGE_UNC_LORA for item in eff_loras):
        eff_loras.insert(0, {"name": DEFAULT_QWEN_IMAGE_UNC_LORA, "strength_model": 1.0, "strength_clip": 1.0, "target": "both"})

    wf: dict[str, Any] = {
        "10": {"class_type": "UNETLoader", "inputs": {"unet_name": eff_unet, "weight_dtype": "default"}},
        "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "6": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {
                "clip": ["11", 0],
                "prompt": prompt,
                "negative_prompt": negative_prompt.strip() if (negative_prompt.strip() and cfg_val > 1.0) else "",
                "resolution": max(w, h),
                "vae": ["12", 0],
            },
        },
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": n}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["12", 0]}},
        "29": {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]}},
    }
    model_ref = _chain_model_only_loras(wf, ["10", 0], eff_loras, id_prefix="qimg_lora")
    wf["14"] = {
        "class_type": "ModelSamplingFlux",
        "inputs": {
            "model": model_ref,
            "max_shift": 0.6935483870967742,
            "base_shift": 0.5,
            "width": w,
            "height": h,
        },
    }
    neg_ref: list[Any] = ["6", 1]
    if cfg_val <= 1.0 or not negative_prompt.strip():
        wf["13"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
        neg_ref = ["13", 0]
    wf["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": used_seed,
            "steps": st,
            "cfg": cfg_val,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
            "model": ["14", 0],
            "positive": ["6", 0],
            "negative": neg_ref,
            "latent_image": ["5", 0],
        },
    }
    return wf, used_seed


def build_qwen_image_edit_workflow(
    prompt: str,
    image_filename: str,
    *,
    mask_filename: Optional[str] = None,
    mask_from_alpha: bool = True,
    denoise: float = 1.0,
    steps: int = 8,
    cfg: float = 1.0,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    loras: Optional[list[dict[str, Any]]] = None,
    unet_name: str = DEFAULT_QWEN_IMAGE_UNET,
    clip_name: str = DEFAULT_QWEN_IMAGE_CLIP,
    vae_name: str = DEFAULT_QWEN_IMAGE_VAE,
    uncensored: bool = False,
    resolution: int = 1024,
    filename_prefix: str = "api_qwen_image_edit",
) -> tuple[dict[str, Any], int]:
    """Build native Qwen-Image 2.1 Omni edit workflow (reference image spliced into TextEncodeQwenImage21)."""
    used_seed = resolve_seed(seed)
    st = max(1, min(60, int(steps)))
    cfg_val = max(0.5, min(15.0, float(cfg)))
    res = align_multiple(resolution, 32, minimum=512, maximum=2048)

    eff_unet = unet_name
    eff_loras = list(normalize_loras(loras))
    if uncensored and unet_name == DEFAULT_QWEN_IMAGE_UNET:
        eff_unet = DEFAULT_QWEN_IMAGE_UNC_UNET
    if uncensored and st <= 8 and not any(item["name"] == DEFAULT_QWEN_IMAGE_UNC_LORA for item in eff_loras):
        eff_loras.insert(0, {"name": DEFAULT_QWEN_IMAGE_UNC_LORA, "strength_model": 1.0, "strength_clip": 1.0, "target": "both"})

    wf: dict[str, Any] = {
        "10": {"class_type": "UNETLoader", "inputs": {"unet_name": eff_unet, "weight_dtype": "default"}},
        "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "20": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
        "6": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {
                "clip": ["11", 0],
                "prompt": prompt,
                "negative_prompt": negative_prompt.strip() if (negative_prompt.strip() and cfg_val > 1.0) else "",
                "resolution": res,
                "vae": ["12", 0],
                "images.image_1": ["20", 0],
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["12", 0]}},
        "29": {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]}},
    }
    model_ref = _chain_model_only_loras(wf, ["10", 0], eff_loras, id_prefix="qimg_lora")
    wf["14"] = {
        "class_type": "ModelSamplingFlux",
        "inputs": {
            "model": model_ref,
            "max_shift": 0.6935483870967742,
            "base_shift": 0.5,
            "width": res,
            "height": res,
        },
    }
    neg_ref: list[Any] = ["6", 1]
    if cfg_val <= 1.0 or not negative_prompt.strip():
        wf["13"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
        neg_ref = ["13", 0]

    # When an explicit inpaint mask is supplied, fall back to VAEEncode + SetLatentNoiseMask with denoise;
    # otherwise use Qwen-Image 2.1's native full-sequence reference-conditioned editing (denoise=1.0).
    if mask_filename:
        dn = max(0.05, min(1.0, float(denoise)))
        wf["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["12", 0]}}
        latent_ref = _attach_edit_mask(wf, ["21", 0], mask_filename, mask_from_alpha)
    else:
        dn = 1.0
        latent_ref = ["6", 2]

    wf["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": used_seed,
            "steps": st,
            "cfg": cfg_val,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": dn,
            "model": ["14", 0],
            "positive": ["6", 0],
            "negative": neg_ref,
            "latent_image": latent_ref,
        },
    }
    return wf, used_seed


# ==============================================================================
# 2b. Anima Aesthetic v1.1 (2B Cosmos-Predict2 anime DiT + Qwen3-0.6B + Wan21 VAE)
# ==============================================================================

def _anima_negative_node(
    wf: dict[str, Any], *, positive_id: str, clip_ref: list[Any], cfg_val: float, negative: str
) -> list[Any]:
    if cfg_val <= 1.0:
        wf["anima_neg"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": [positive_id, 0]}}
        return ["anima_neg", 0]
    wf["anima_neg"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
    return ["anima_neg", 0]


def build_anima_t2i_workflow(
    prompt: str,
    *,
    width: int = 896,
    height: int = 1152,
    batch_size: int = 1,
    steps: int = 30,
    cfg: float = 4.5,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    loras: Optional[list[dict[str, Any]]] = None,
    unet_name: str = DEFAULT_ANIMA_UNET,
    clip_name: str = DEFAULT_ANIMA_CLIP,
    vae_name: str = DEFAULT_ANIMA_VAE,
    filename_prefix: str = "api_anima_t2i",
) -> tuple[dict[str, Any], int]:
    """Anima Aesthetic v1.1: UNETLoader + CLIPLoader(stable_diffusion) + Qwen-Image VAE (built-in shift 3.0).

    Official recommended settings: 30-50 steps, CFG 4-5, er_sde / simple. Do not prepend score_* tags.
    """
    used_seed = resolve_seed(seed)
    w = align_multiple(width, 16, minimum=512, maximum=1536)
    h = align_multiple(height, 16, minimum=512, maximum=1536)
    n = max(1, min(4, int(batch_size)))
    st = max(4, min(60, int(steps)))
    cfg_val = max(1.0, min(8.0, float(cfg)))
    neg = negative_prompt.strip() or DEFAULT_ANIMA_NEGATIVE

    wf: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "stable_diffusion", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt.strip(), "clip": ["2", 0]}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": n}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]}},
    }
    model_ref = _chain_model_only_loras(wf, ["1", 0], normalize_loras(loras), id_prefix="anima_lora")
    neg_ref = _anima_negative_node(wf, positive_id="6", clip_ref=["2", 0], cfg_val=cfg_val, negative=neg)
    wf["7"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": used_seed,
            "steps": st,
            "cfg": cfg_val,
            "sampler_name": "er_sde",
            "scheduler": "simple",
            "positive": ["6", 0],
            "negative": neg_ref,
            "model": model_ref,
            "latent_image": ["5", 0],
            "denoise": 1.0,
        },
    }
    return wf, used_seed


def build_anima_edit_workflow(
    prompt: str,
    image_filename: str,
    *,
    mask_filename: Optional[str] = None,
    mask_from_alpha: bool = True,
    denoise: float = 0.6,
    steps: int = 30,
    cfg: float = 4.5,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    loras: Optional[list[dict[str, Any]]] = None,
    unet_name: str = DEFAULT_ANIMA_UNET,
    clip_name: str = DEFAULT_ANIMA_CLIP,
    vae_name: str = DEFAULT_ANIMA_VAE,
    filename_prefix: str = "api_anima_edit",
) -> tuple[dict[str, Any], int]:
    used_seed = resolve_seed(seed)
    dn = max(0.05, min(1.0, float(denoise)))
    st = max(4, min(60, int(steps)))
    cfg_val = max(1.0, min(8.0, float(cfg)))
    neg = negative_prompt.strip() or DEFAULT_ANIMA_NEGATIVE
    wf: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "stable_diffusion", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt.strip(), "clip": ["2", 0]}},
        "20": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
        "21": {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["3", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]}},
    }
    model_ref = _chain_model_only_loras(wf, ["1", 0], normalize_loras(loras), id_prefix="anima_lora")
    neg_ref = _anima_negative_node(wf, positive_id="6", clip_ref=["2", 0], cfg_val=cfg_val, negative=neg)
    latent_ref = _attach_edit_mask(wf, ["21", 0], mask_filename, mask_from_alpha)
    wf["7"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": used_seed,
            "steps": st,
            "cfg": cfg_val,
            "sampler_name": "er_sde",
            "scheduler": "simple",
            "positive": ["6", 0],
            "negative": neg_ref,
            "model": model_ref,
            "latent_image": latent_ref,
            "denoise": dn,
        },
    }
    return wf, used_seed


# ==============================================================================
# 2c. WAI-NSFW-Illustrious v17 Full FP16 (Anime SDXL, Euler a + CLIP skip -2)
# ==============================================================================

def _format_illustrious_prompt(prompt: str) -> str:
    p = prompt.strip()
    if "masterpiece" in p.lower() or "best quality" in p.lower():
        return p
    return f"{DEFAULT_ILLUSTRIOUS_QUALITY_PREFIX}, {p}"


def build_illustrious_t2i_workflow(
    prompt: str,
    *,
    width: int = 832,
    height: int = 1216,
    batch_size: int = 1,
    steps: int = 28,
    cfg: float = 5.5,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    loras: Optional[list[dict[str, Any]]] = None,
    ckpt_name: str = DEFAULT_ILLUSTRIOUS_CKPT,
    filename_prefix: str = "api_illustrious_t2i",
) -> tuple[dict[str, Any], int]:
    """WAI-NSFW-Illustrious v17: CheckpointLoaderSimple + CLIPSetLastLayer(-2) + Euler a, 28 steps, CFG 5.5."""
    used_seed = resolve_seed(seed)
    w = align_multiple(width, 8, minimum=512, maximum=1536)
    h = align_multiple(height, 8, minimum=512, maximum=1536)
    n = max(1, min(4, int(batch_size)))
    st = max(15, min(50, int(steps)))
    cfg_val = max(2.5, min(9.0, float(cfg)))
    pos = _format_illustrious_prompt(prompt)
    neg = negative_prompt.strip() or DEFAULT_ILLUSTRIOUS_NEGATIVE
    wf: dict[str, Any] = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": n}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "29": {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]}},
    }
    model_ref, clip_ref = _chain_full_loras(wf, ["4", 0], ["4", 1], normalize_loras(loras), id_prefix="ill_lora")
    wf["14"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": clip_ref, "stop_at_clip_layer": -2}}
    wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["14", 0]}}
    wf["7"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["14", 0]}}
    wf["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": used_seed,
            "steps": st,
            "cfg": cfg_val,
            "sampler_name": "euler_ancestral",
            "scheduler": "normal",
            "denoise": 1.0,
            "model": model_ref,
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0],
        },
    }
    return wf, used_seed


def build_illustrious_edit_workflow(
    prompt: str,
    image_filename: str,
    *,
    mask_filename: Optional[str] = None,
    mask_from_alpha: bool = True,
    denoise: float = 0.6,
    steps: int = 28,
    cfg: float = 5.5,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    loras: Optional[list[dict[str, Any]]] = None,
    ckpt_name: str = DEFAULT_ILLUSTRIOUS_CKPT,
    filename_prefix: str = "api_illustrious_edit",
) -> tuple[dict[str, Any], int]:
    used_seed = resolve_seed(seed)
    dn = max(0.05, min(1.0, float(denoise)))
    st = max(15, min(50, int(steps)))
    cfg_val = max(2.5, min(9.0, float(cfg)))
    pos = _format_illustrious_prompt(prompt)
    neg = negative_prompt.strip() or DEFAULT_ILLUSTRIOUS_NEGATIVE
    wf: dict[str, Any] = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "20": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
        "21": {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["4", 2]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "29": {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]}},
    }
    model_ref, clip_ref = _chain_full_loras(wf, ["4", 0], ["4", 1], normalize_loras(loras), id_prefix="ill_lora")
    wf["14"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": clip_ref, "stop_at_clip_layer": -2}}
    wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["14", 0]}}
    wf["7"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["14", 0]}}
    latent_ref = _attach_edit_mask(wf, ["21", 0], mask_filename, mask_from_alpha)
    wf["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": used_seed,
            "steps": st,
            "cfg": cfg_val,
            "sampler_name": "euler_ancestral",
            "scheduler": "normal",
            "denoise": dn,
            "model": model_ref,
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": latent_ref,
        },
    }
    return wf, used_seed


# ==============================================================================
# 2d. Plan C — NoobAI-XL V-Pred 1.0 (explicit anime, Euler + v-prediction)
# ==============================================================================

def build_noobai_t2i_workflow(
    prompt: str,
    *,
    width: int = 832,
    height: int = 1216,
    batch_size: int = 1,
    steps: int = 30,
    cfg: float = 4.5,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    loras: Optional[list[dict[str, Any]]] = None,
    ckpt_name: str = DEFAULT_NOOBAI_CKPT,
    filename_prefix: str = "api_noobai_t2i",
) -> tuple[dict[str, Any], int]:
    """NoobAI-XL V-Pred: Euler only, ModelSamplingDiscrete v_prediction + ZSNR, CFG 4-5."""
    used_seed = resolve_seed(seed)
    w = align_multiple(width, 8, minimum=512, maximum=1536)
    h = align_multiple(height, 8, minimum=512, maximum=1536)
    n = max(1, min(4, int(batch_size)))
    st = max(20, min(40, int(steps)))
    cfg_val = max(3.0, min(6.0, float(cfg)))
    pos = _format_noobai_prompt(prompt)
    neg = negative_prompt.strip() or DEFAULT_NOOBAI_NEGATIVE
    wf: dict[str, Any] = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": n}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "29": {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]}},
    }
    model_ref, clip_ref = _chain_full_loras(wf, ["4", 0], ["4", 1], normalize_loras(loras), id_prefix="noob_lora")
    wf["15"] = {
        "class_type": "ModelSamplingDiscrete",
        "inputs": {"model": model_ref, "sampling": "v_prediction", "zsnr": True},
    }
    wf["14"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": clip_ref, "stop_at_clip_layer": -2}}
    wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["14", 0]}}
    wf["7"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["14", 0]}}
    wf["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": used_seed,
            "steps": st,
            "cfg": cfg_val,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
            "model": ["15", 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0],
        },
    }
    return wf, used_seed


def build_noobai_edit_workflow(
    prompt: str,
    image_filename: str,
    *,
    mask_filename: Optional[str] = None,
    mask_from_alpha: bool = True,
    denoise: float = 0.6,
    steps: int = 30,
    cfg: float = 4.5,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    loras: Optional[list[dict[str, Any]]] = None,
    ckpt_name: str = DEFAULT_NOOBAI_CKPT,
    filename_prefix: str = "api_noobai_edit",
) -> tuple[dict[str, Any], int]:
    used_seed = resolve_seed(seed)
    dn = max(0.05, min(1.0, float(denoise)))
    st = max(20, min(40, int(steps)))
    cfg_val = max(3.0, min(6.0, float(cfg)))
    pos = _format_noobai_prompt(prompt)
    neg = negative_prompt.strip() or DEFAULT_NOOBAI_NEGATIVE
    wf: dict[str, Any] = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "20": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
        "21": {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["4", 2]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "29": {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]}},
    }
    model_ref, clip_ref = _chain_full_loras(wf, ["4", 0], ["4", 1], normalize_loras(loras), id_prefix="noob_lora")
    wf["15"] = {
        "class_type": "ModelSamplingDiscrete",
        "inputs": {"model": model_ref, "sampling": "v_prediction", "zsnr": True},
    }
    wf["14"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": clip_ref, "stop_at_clip_layer": -2}}
    wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["14", 0]}}
    wf["7"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["14", 0]}}
    latent_ref = _attach_edit_mask(wf, ["21", 0], mask_filename, mask_from_alpha)
    wf["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": used_seed,
            "steps": st,
            "cfg": cfg_val,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": dn,
            "model": ["15", 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": latent_ref,
        },
    }
    return wf, used_seed


def _format_noobai_prompt(prompt: str) -> str:
    p = prompt.strip()
    if "masterpiece" in p.lower() or "best quality" in p.lower():
        return p
    return f"{DEFAULT_NOOBAI_QUALITY_PREFIX}, {p}"


# ==============================================================================
# 4. LTX-2.5 Uncensored v1.1 FP8 Video + Synced Audio (up to 20s / 481 frames)
# ==============================================================================

def h3_weights(pack: str) -> dict[str, str]:
    from model_catalog import h3_assets
    return {('text_encoder' if k == 'encoder' else k): a['target'].rsplit('/', 1)[1]
            for k, a in h3_assets(pack).items()}


def _h3_node(class_type: str, **inputs: Any) -> dict:
    return {"class_type": class_type, "inputs": inputs}


def _h3_base(pack: str) -> dict:
    weights = h3_weights(pack)
    wf = {
        "1": _h3_node("UNETLoader", unet_name=weights["backbone"], weight_dtype="default"),
        "2": _h3_node("CLIPLoader", clip_name=weights["text_encoder"], type="minimax", device="default"),
        "3": _h3_node("VAELoader", vae_name=weights.get("image_vae") or weights["video_vae"]),
        "8": _h3_node("VAEDecode", samples=["7", 0], vae=["3", 0]),
    }
    if "audio_vae" in weights:
        wf["4"] = _h3_node("VAELoader", vae_name=weights["audio_vae"])
    return wf


def build_h3_image_workflow(prompt: str, *, width: int, height: int, images=(), seed=None, steps=6):
    """Core H3 Image template, with the optional prompt-expander bypassed."""
    if len(images) > 16 or width * height > 20 * 1024**2 or not 1 <= steps <= 60:
        raise ValueError("H3 Image: at most 16 images, 20 MP and 1..60 steps")
    wf = _h3_base("h3_image")
    used = resolve_seed(seed)
    refs = {}
    for i, filename in enumerate(images, 1):
        wf[str(100+i)] = _h3_node("LoadImage", image=filename)
        refs[f"images.image_{i}"] = [str(100+i), 0]
    wf.update({
        "5": _h3_node("MiniMaxH3ImageConditioning", clip=["2", 0], vae=["3", 0], prompt=prompt,
                      width=width, height=height, **refs),
        "6": _h3_node("ConditioningZeroOut", conditioning=["5", 0]),
        "7": _h3_node("KSampler", model=["1", 0], positive=["5", 0], negative=["6", 0], latent_image=["5", 1],
                      seed=used, steps=steps, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0),
        "9": _h3_node("SaveImage", images=["8", 0], filename_prefix="api_h3_t2i" if not images else "api_h3_edit"),
    })
    return wf, used


def h3_frame_count(duration: float, frames: Optional[int]) -> int:
    if frames is not None:
        if not 107 <= frames <= 362 or (frames - 5) % 17:
            raise ValueError("H3 frames must be 17k+5 within 107..362 (e.g. 124)")
        return frames
    if not 4 <= duration <= 15:
        raise ValueError("H3 duration must be 4..15 seconds")
    return 5 + 17 * math.ceil((round(duration * 24) - 5) / 17)


def build_h3_video_workflow(prompt: str, *, pack: str, width: int, height: int, frames: int,
                            images=(), videos=(), audios=(), seed=None, steps=20):
    """FL2VA and Ref2VA use distinct DiTs; both sample a joint AV latent."""
    h3_frame_count(0, frames)
    if width * height > 1024**2 or not 1 <= steps <= 60:
        raise ValueError("H3 video: at most 1 MP and 1..60 steps")
    wf = _h3_base(pack)
    used = resolve_seed(seed)
    inputs = dict(clip=["2", 0], vae=["3", 0], prompt=prompt, width=width, height=height, length=frames)
    if pack == "h3_video":
        if len(images) > 2 or videos or audios:
            raise ValueError("FL2VA accepts only first and last images; use h3_ref for mixed references")
        cond = "MiniMaxH3ImageToVideo"
        mode = ("t2v", "i2v", "fl2v")[len(images)]
    elif pack == "h3_ref":
        count = len(images) + len(videos) + len(audios)
        if not 1 <= count <= 12 or len(images) > 9 or len(videos) > 3 or len(audios) > 3:
            raise ValueError("Ref2VA requires 1..12 references (up to 9 images, 3 videos, 3 audios)")
        cond, mode = "MiniMaxH3ReferenceToVideo", "r2v"
        inputs.update(audio_vae=["4", 0], ref_image_size="match")
    else:
        raise ValueError("Unknown H3 video mode")
    for i, name in enumerate(images):
        wf[str(100+i)] = _h3_node("LoadImage", image=name)
        key = ("first_frame", "last_frame")[i] if pack == "h3_video" else f"ref_images.ref_image_{i}"
        inputs[key] = [str(100+i), 0]
    for i, name in enumerate(videos):
        wf[str(200+i)] = _h3_node("LoadVideo", file=name)
        wf[str(210+i)] = _h3_node("GetVideoComponents", video=[str(200+i), 0])
        inputs[f"ref_videos.ref_video_{i}"] = [str(210+i), 0]
    for i, name in enumerate(audios):
        wf[str(300+i)] = _h3_node("LoadAudio", audio=name)
        inputs[f"ref_audios.ref_audio_{i}"] = [str(300+i), 0]
    wf.update({
        "5": _h3_node(cond, **inputs),
        "6": _h3_node("BasicGuider", model=["1", 0], conditioning=["5", 0]),
        "10": _h3_node("KSamplerSelect", sampler_name="res_multistep"),
        "11": _h3_node("BasicScheduler", model=["1", 0], scheduler="simple", steps=steps, denoise=1.0),
        "12": _h3_node("RandomNoise", noise_seed=used),
        "7": _h3_node("SamplerCustomAdvanced", noise=["12", 0], guider=["6", 0], sampler=["10", 0],
                      sigmas=["11", 0], latent_image=["5", 1]),
        "13": _h3_node("VAEDecodeAudio", samples=["7", 0], vae=["4", 0]),
        "14": _h3_node("CreateVideo", images=["8", 0], audio=["13", 0], fps=24.0),
        "15": _h3_node("SaveVideo", video=["14", 0], filename_prefix="video/api_" + pack, format="mp4", codec="h264"),
    })
    return wf, used, dict(mode=mode, width=width, height=height, frames=frames, fps=24,
                          duration_sec=round(frames / 24, 3), steps=steps, audio=True)


def build_ltx25_video_workflow(
    prompt: str,
    *,
    image_filename: Optional[str] = None,
    width: int = 1280,
    height: int = 704,
    duration_sec: float = 5.0,
    frames: Optional[int] = None,
    fps: int = 24,
    seed: Optional[int] = None,
    strength: float = 0.7,
    video_cfg: float = 1.0,
    audio_cfg: float = 1.0,
    negative_prompt: str = DEFAULT_LTX25_NEGATIVE,
    unet_name: str = DEFAULT_LTX25_UNC_UNET,
    clip_name: str = DEFAULT_LTX25_UNC_CLIP,
    video_vae_name: str = DEFAULT_LTX25_UNC_VIDEO_VAE,
    audio_vae_name: str = DEFAULT_LTX25_UNC_AUDIO_VAE,
    upscaler_name: str = DEFAULT_LTX25_UPSCALER,
    filename_prefix: str = "video/api_ltx25_unc",
) -> tuple[dict[str, Any], int, dict[str, Any]]:
    used_seed = resolve_seed(seed)
    out_w = align_multiple(width, 64, minimum=512, maximum=1920)
    out_h = align_multiple(height, 64, minimum=384, maximum=1920)
    s1_w = out_w // 2
    s1_h = out_h // 2
    fps_val = max(12, min(50, int(fps)))
    length = align_ltx_frames(frames, float(duration_sec), fps_val)
    i2v_strength = max(0.0, min(1.0, float(strength)))
    v_cfg = max(0.5, min(10.0, float(video_cfg)))
    a_cfg = max(0.5, min(10.0, float(audio_cfg)))

    wf: dict[str, Any] = {
        "384": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "387": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "ltxv", "device": "default"}},
        "385": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae_name}},
        "386": {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae_name}},
        "371": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": upscaler_name}},
        "364": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["387", 0]}},
        "373": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt or DEFAULT_LTX25_NEGATIVE, "clip": ["387", 0]}},
        "365": {
            "class_type": "LTXVConditioning",
            "inputs": {"positive": ["364", 0], "negative": ["373", 0], "frame_rate": float(fps_val)},
        },
        "356": {
            "class_type": "EmptyLTXVLatentVideo",
            "inputs": {"width": s1_w, "height": s1_h, "length": length, "batch_size": 1},
        },
        "366": {
            "class_type": "LTXVEmptyLatentAudio",
            "inputs": {"audio_vae": ["386", 0], "frames_number": length, "frame_rate": fps_val, "batch_size": 1},
        },
        "339": {"class_type": "RandomNoise", "inputs": {"noise_seed": used_seed}},
        "352": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "404": {
            "class_type": "ManualSigmas",
            "inputs": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"},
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
        "367": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["344", 0]}},
        "348": {
            "class_type": "LTXVLatentUpsampler",
            "inputs": {"samples": ["367", 0], "upscale_model": ["371", 0], "vae": ["385", 0]},
        },
        "338": {"class_type": "RandomNoise", "inputs": {"noise_seed": (used_seed + 42) & ((1 << 53) - 1)}},
        "341": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "395": {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.85, 0.7250, 0.4219, 0.0"}},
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
        "369": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["368", 0]}},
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
        "358": {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["369", 1], "audio_vae": ["386", 0]}},
        "370": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["374", 0], "audio": ["358", 0], "fps": float(fps_val)},
        },
        "75": {
            "class_type": "SaveVideo",
            "inputs": {"video": ["370", 0], "filename_prefix": filename_prefix, "format": "auto", "codec": "auto"},
        },
    }

    if image_filename:
        wf["395_img"] = {"class_type": "LoadImage", "inputs": {"image": image_filename}}
        # Aspect-safe center-crop resize to exact output dimensions so portrait/square inputs never distort.
        wf["351"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["395_img", 0],
                "upscale_method": "lanczos",
                "width": out_w,
                "height": out_h,
                "crop": "center",
            },
        }
        wf["350"] = {"class_type": "LTXVPreprocess", "inputs": {"image": ["351", 0], "img_compression": 18}}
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


# ==============================================================================
# 5. Plan B — Wan 2.2 14B MoE Video (Full FP16 I2V + optional LightX2V fast mode)
# ==============================================================================

def normalize_wan_lora_preset(raw: Optional[str]) -> str:
    """Validate optional Wan 2.2 bundled LoRA preset (`none`, `nsfw`, `anime`, `anime_nsfw`)."""
    val = (raw or "").strip().lower().replace("-", "_")
    if not val or val in ("none", "off", "false", "0"):
        return ""
    if val in ("nsfw_anime", "hentai", "anime_adult"):
        val = "anime_nsfw"
    if val not in WAN22_LORA_PRESETS:
        raise ValueError(
            f"unsupported Wan 2.2 lora_preset {raw!r}; expected one of: none, nsfw, anime, anime_nsfw"
        )
    return val


def build_wan22_video_workflow(
    prompt: str,
    *,
    image_filename: Optional[str] = None,
    precision: str = "fp16",
    fast: bool = False,
    width: int = 832,
    height: int = 480,
    duration_sec: float = 5.0,
    frames: Optional[int] = None,
    fps: int = 16,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    shift: float = 5.0,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    loras: Optional[list[dict[str, Any]]] = None,
    lora_preset: str = "",
    high_noise_unet: Optional[str] = None,
    low_noise_unet: Optional[str] = None,
    clip_name: str = DEFAULT_WAN22_CLIP,
    vae_name: str = DEFAULT_WAN22_VAE,
    filename_prefix: str = "video/api_wan22",
) -> tuple[dict[str, Any], int, dict[str, Any]]:
    """Build official dual-expert Wan 2.2 14B MoE I2V workflow (High-Noise -> Low-Noise KSamplerAdvanced + Tiled VAE).

    - `fast=False` (default, max quality): 20 steps (10 high + 10 low), cfg=3.5, no distilled LoRA.
    - `fast=True`  (fast preview):         4 steps (2 high + 2 low), cfg=1.0, official LightX2V 4-step LoRA pair.
    - `lora_preset`: optional bundled preset (`nsfw`, `anime`, `anime_nsfw`) applied cleanly to high/low experts.
    """
    _ = precision  # Kept for signature compatibility; only full FP16 I2V weights are staged.
    if not image_filename:
        raise ValueError("Wan 2.2 14B MoE requires an input image (I2V); use 2-stage T2I->I2V pipeline for T2V")
    used_seed = resolve_seed(seed)
    out_w = align_multiple(width, 16, minimum=320, maximum=1280)
    out_h = align_multiple(height, 16, minimum=320, maximum=1280)
    fps_val = max(8, min(30, int(fps)))
    length = align_wan_frames(frames, float(duration_sec), fps_val)

    if fast:
        total_steps = max(4, min(12, int(steps))) if steps is not None else 4
        # LightX2V 4-step LoRA MUST run at cfg=1.0 (cfg=3.5 causes burn/saturation artifacts).
        cfg_val = 1.0
    else:
        total_steps = max(10, min(50, int(steps))) if steps is not None else 20
        cfg_val = max(1.0, min(10.0, float(cfg))) if cfg is not None else 3.5
    split_step = max(1, total_steps // 2)

    hi_unet = high_noise_unet or DEFAULT_WAN22_I2V_HIGH_FP16
    lo_unet = low_noise_unet or DEFAULT_WAN22_I2V_LOW_FP16
    fast_lora_hi = DEFAULT_WAN22_I2V_LORA_HIGH
    fast_lora_lo = DEFAULT_WAN22_I2V_LORA_LOW

    preset_key = normalize_wan_lora_preset(lora_preset)
    neg = negative_prompt.strip() or DEFAULT_WAN22_NEGATIVE
    if preset_key in ("anime", "anime_nsfw") and "realistic" not in neg.lower():
        neg = f"{neg}, {DEFAULT_WAN22_ANIME_NEGATIVE_SUFFIX}"

    user_loras = normalize_loras(loras)
    eff_loras: list[dict[str, Any]] = []
    if preset_key:
        user_names = {item["name"] for item in user_loras}
        for spec in WAN22_LORA_PRESETS[preset_key]:
            if spec["name"] not in user_names:
                eff_loras.append(dict(spec))
    eff_loras.extend(user_loras)

    wf: dict[str, Any] = {
        "95": {"class_type": "UNETLoader", "inputs": {"unet_name": hi_unet, "weight_dtype": "default"}},
        "96": {"class_type": "UNETLoader", "inputs": {"unet_name": lo_unet, "weight_dtype": "default"}},
        "84": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "wan", "device": "default"}},
        "90": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "93": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["84", 0]}},
        "89": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["84", 0]}},
    }

    hi_ref: list[Any] = ["95", 0]
    lo_ref: list[Any] = ["96", 0]
    if fast:
        wf["101"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": hi_ref, "lora_name": fast_lora_hi, "strength_model": 1.0},
        }
        wf["102"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": lo_ref, "lora_name": fast_lora_lo, "strength_model": 1.0},
        }
        hi_ref = ["101", 0]
        lo_ref = ["102", 0]

    hi_ref = _chain_model_only_loras(wf, hi_ref, eff_loras, id_prefix="wan_hi_lora", branch="high")
    lo_ref = _chain_model_only_loras(wf, lo_ref, eff_loras, id_prefix="wan_lo_lora", branch="low")

    wf["104"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": hi_ref, "shift": float(shift)}}
    wf["103"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": lo_ref, "shift": float(shift)}}

    wf["97"] = {"class_type": "LoadImage", "inputs": {"image": image_filename}}
    wf["97_scale"] = {
        "class_type": "ImageScale",
        "inputs": {
            "image": ["97", 0],
            "upscale_method": "lanczos",
            "width": out_w,
            "height": out_h,
            "crop": "center",
        },
    }
    wf["98"] = {
        "class_type": "WanImageToVideo",
        "inputs": {
            "positive": ["93", 0],
            "negative": ["89", 0],
            "vae": ["90", 0],
            "start_image": ["97_scale", 0],
            "width": out_w,
            "height": out_h,
            "length": length,
            "batch_size": 1,
        },
    }
    pos_ref, neg_ref, lat_ref = ["98", 0], ["98", 1], ["98", 2]

    wf["86"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": ["104", 0],
            "add_noise": "enable",
            "noise_seed": used_seed,
            "steps": total_steps,
            "cfg": cfg_val,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": lat_ref,
            "start_at_step": 0,
            "end_at_step": split_step,
            "return_with_leftover_noise": "enable",
        },
    }
    wf["85"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": ["103", 0],
            "add_noise": "disable",
            "noise_seed": 0,
            "steps": total_steps,
            "cfg": cfg_val,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": ["86", 0],
            "start_at_step": split_step,
            "end_at_step": total_steps,
            "return_with_leftover_noise": "disable",
        },
    }
    wf["87"] = {
        "class_type": "VAEDecodeTiled",
        "inputs": {
            "samples": ["85", 0],
            "vae": ["90", 0],
            "tile_size": 512,
            "overlap": 64,
            "temporal_size": 64,
            "temporal_overlap": 16,
        },
    }
    wf["94"] = {
        "class_type": "CreateVideo",
        "inputs": {"images": ["87", 0], "fps": float(fps_val)},
    }
    wf["108"] = {
        "class_type": "SaveVideo",
        "inputs": {"video": ["94", 0], "filename_prefix": filename_prefix, "format": "auto", "codec": "auto"},
    }

    meta = {
        "mode": "i2v",
        "precision": "fp16",
        "fast": bool(fast),
        "steps": total_steps,
        "cfg": cfg_val,
        "width": out_w,
        "height": out_h,
        "frames": length,
        "fps": fps_val,
        "duration_sec": round((length - 1) / fps_val, 2),
    }
    if preset_key:
        meta["lora_preset"] = preset_key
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
    assert parse_size("3:4") == (896, 1152)
    assert parse_size("1280x720", step=64) == (1280, 704)
    assert parse_size("landscape") == (1280, 768)
    # Video presets stay distinct from 1MP image presets and still align to model step.
    assert parse_size("3:4", default=(720, 1280), step=16, minimum=320, maximum=1280, preset_profile="video_720") == (768, 1024)
    assert parse_size("9:16", default=(720, 1280), step=16, minimum=320, maximum=1280, preset_profile="video_720") == (720, 1280)
    assert parse_size("3:4", default=(832, 480), step=16, minimum=320, maximum=1280, preset_profile="video_480") == (576, 768)
    assert parse_size("portrait", default=(1280, 704), step=64, minimum=512, maximum=1920, preset_profile="video_720") == (704, 1280)
    assert parse_size("auto", default=(720, 1280), step=16, minimum=320, maximum=1280, preset_profile="video_720") == (720, 1280)
    # Strict bounds reject out-of-range sizes and unknown tags like "4k"/"2k" instead of silently clamping.
    for bad_sz in ("3840x2160", "2560x1440", "4k", "2k", "128x128"):
        try:
            parse_size(bad_sz, step=16, minimum=256, maximum=2048, strict_bounds=True)
            raise AssertionError(f"expected strict_bounds rejection for {bad_sz}")
        except ValueError:
            pass
    # In-range non-multiples still snap cleanly under strict_bounds=True.
    assert parse_size("1280x720", step=64, minimum=512, maximum=1920, strict_bounds=True) == (1280, 704)
    assert keyframe_size_for_video(832, 480)[0] > keyframe_size_for_video(832, 480)[1]
    assert keyframe_size_for_video(480, 832)[1] > keyframe_size_for_video(480, 832)[0]
    assert align_ltx_frames(None, 20.0, 24) == 481
    assert align_ltx_frames(None, 5.0, 24) == 121
    assert align_wan_frames(None, 5.0, 16) == 81
    assert align_wan_frames(None, 10.0, 16) == 161

    # LoRA sanitization security checks
    loras = normalize_loras(
        [
            "style.safetensors:0.8",
            {"name": "sub\\motion.safetensors", "strength": 0.9, "target": "high"},
            {"name": "unet_only.safetensors", "strength": 0.7, "target": "model"},
            {"name": "clip_only.safetensors", "strength": 0.6, "target": "clip"},
        ]
    )
    assert len(loras) == 4 and loras[1]["name"] == "sub/motion.safetensors" and loras[1]["target"] == "high"
    for bad in (
        "../evil.safetensors",
        "foo\\..\\..\\evil.safetensors",
        "sub/./evil.safetensors",
        "sub//evil.safetensors",
        "C:\\evil.safetensors",
        "evil\x00.safetensors",
        "/etc/passwd.safetensors",
        "bad.ckpt",
        "style.safetensors:nan",
        "style.safetensors:inf",
        {"name": "style.safetensors", "strength": float("nan")},
        {"name": "style.safetensors", "strength_clip": float("-inf")},
        {"name": "style.safetensors", "strength": True},
        {"name": "style.safetensors", "strength_clip": False},
    ):
        try:
            normalize_loras([bad])
            raise AssertionError(f"expected rejection for {bad!r}")
        except ValueError:
            pass

    # Verify target="model" and target="clip" across NoobAI SDXL full LoraLoader, Qwen UNET-only image, and Wan 2.2 dual-expert
    wf_nb_targets, _ = build_noobai_t2i_workflow(
        "1girl",
        loras=[
            {"name": "m.safetensors", "strength": 0.8, "target": "model"},
            {"name": "c.safetensors", "strength": 0.5, "target": "clip"},
        ],
        seed=1,
    )
    assert wf_nb_targets["noob_lora_0"]["class_type"] == "LoraLoader"
    assert wf_nb_targets["noob_lora_0"]["inputs"]["strength_model"] == 0.8
    assert wf_nb_targets["noob_lora_0"]["inputs"]["strength_clip"] == 0.0
    assert wf_nb_targets["noob_lora_1"]["inputs"]["strength_model"] == 0.0
    assert wf_nb_targets["noob_lora_1"]["inputs"]["strength_clip"] == 0.5

    wf_q_m, _ = build_qwen_image_t2i_workflow(
        "portrait", loras=[{"name": "style.safetensors", "strength": 0.75, "target": "model"}], seed=2
    )
    assert wf_q_m["qimg_lora_0"]["class_type"] == "LoraLoaderModelOnly"
    assert wf_q_m["qimg_lora_0"]["inputs"]["strength_model"] == 0.75
    for bad_img_target in ("high", "low", "clip"):
        try:
            build_qwen_image_t2i_workflow("portrait", loras=[{"name": "m.safetensors", "target": bad_img_target}], seed=2)
            raise AssertionError(f"expected ValueError for Qwen-Image target={bad_img_target}")
        except ValueError:
            pass

    wf_wan_m, _, _ = build_wan22_video_workflow(
        "motion", image_filename="k.png", loras=[{"name": "m.safetensors", "strength": 0.7, "target": "model"}], seed=3
    )
    assert "wan_hi_lora_0" in wf_wan_m and "wan_lo_lora_0" in wf_wan_m
    try:
        build_wan22_video_workflow(
            "motion", image_filename="k.png", loras=[{"name": "c.safetensors", "target": "clip"}], seed=3
        )
        raise AssertionError("expected ValueError for Wan target='clip'")
    except ValueError:
        pass

    def _make_png(w: int, h: int, color_type: int, pixel_bytes: bytes, *, bit_depth: int = 8, raw_zlib: Optional[bytes] = None) -> bytes:
        def _chunk(tag: bytes, payload: bytes) -> bytes:
            return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 0)
        idat = raw_zlib if raw_zlib is not None else zlib.compress(b"\x00" + pixel_bytes)
        return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")

    assert png_has_alpha(_make_png(1, 1, 6, bytes([255, 255, 255, 0])))
    assert not png_has_alpha(_make_png(1, 1, 6, bytes([255, 255, 255, 255])))
    assert not png_has_alpha(_make_png(1, 1, 2, bytes([255, 255, 255])))
    # 16-bit RGBA opaque vs transparent
    assert not png_has_alpha(_make_png(1, 1, 6, b"\x12\x34\x56\x78\x9a\xbc\xff\xff", bit_depth=16))
    assert png_has_alpha(_make_png(1, 1, 6, b"\x12\x34\x56\x78\x9a\xbc\xff\xfe", bit_depth=16))
    # Oversized zlib stream (bomb protection): _png_alpha_has_transparency bounds decompression and returns None (fail-open True)
    bomb_zlib = zlib.compress(b"\x00" * 4096)
    assert _png_alpha_has_transparency(1, 1, 8, 6, bomb_zlib) is None
    assert png_has_alpha(_make_png(1, 1, 6, b"", raw_zlib=bomb_zlib)) is True

    # Qwen-Image 2.1 (SFW & Uncensored + chained custom LoRA) and LTX-2.5 (Official & Uncensored)
    wf_qi, sqi = build_qwen_image_t2i_workflow("neon sign reading 夜市拉面", seed=43)
    assert sqi == 43 and wf_qi["10"]["inputs"]["unet_name"] == DEFAULT_QWEN_IMAGE_UNET
    assert wf_qi["11"]["inputs"]["type"] == "qwen_image" and wf_qi["6"]["class_type"] == "TextEncodeQwenImage21"
    wf_qiu, _ = build_qwen_image_t2i_workflow(
        "portrait", steps=4, uncensored=True, loras=["user_style.safetensors:0.7"], seed=44
    )
    assert wf_qiu["10"]["inputs"]["unet_name"] == DEFAULT_QWEN_IMAGE_UNC_UNET
    assert wf_qiu["qimg_lora_0"]["inputs"]["lora_name"] == DEFAULT_QWEN_IMAGE_UNC_LORA
    assert wf_qiu["qimg_lora_1"]["inputs"]["lora_name"] == "user_style.safetensors"
    assert wf_qiu["qimg_lora_1"]["inputs"]["model"] == ["qimg_lora_0", 0]
    wf_qie, _ = build_qwen_image_edit_workflow("change jacket to leather", "src.png", uncensored=True, steps=4, seed=45)
    assert wf_qie["6"]["inputs"]["images.image_1"] == ["20", 0] and wf_qie["3"]["inputs"]["latent_image"] == ["6", 2]
    wf_ltx, _, m_ltx = build_ltx25_video_workflow("zoom in", image_filename="start.png", duration_sec=15, fps=24, seed=10)
    assert m_ltx["frames"] == 361 and wf_ltx["351"]["class_type"] == "ImageScale"
    wf_ltxu, _, m_ltxu = build_ltx25_video_workflow(
        "cinematic motion",
        unet_name=DEFAULT_LTX25_UNC_UNET,
        clip_name=DEFAULT_LTX25_UNC_CLIP,
        video_vae_name=DEFAULT_LTX25_UNC_VIDEO_VAE,
        audio_vae_name=DEFAULT_LTX25_UNC_AUDIO_VAE,
        seed=15,
    )
    assert wf_ltxu["384"]["inputs"]["unet_name"] == DEFAULT_LTX25_UNC_UNET and m_ltxu["frames"] == 121

    # Anima Aesthetic v1.1 (UNETLoader + CLIPLoader stable_diffusion + Qwen-Image VAE + er_sde)
    wf_an, _ = build_anima_t2i_workflow(
        "1girl, cherry blossoms at dusk", loras=[{"name": "style.safetensors", "strength": 0.7, "target": "model"}], seed=12
    )
    assert wf_an["1"]["inputs"]["unet_name"] == DEFAULT_ANIMA_UNET
    assert wf_an["2"]["inputs"]["clip_name"] == DEFAULT_ANIMA_CLIP and wf_an["2"]["inputs"]["type"] == "stable_diffusion"
    assert wf_an["3"]["inputs"]["vae_name"] == DEFAULT_ANIMA_VAE
    assert wf_an["anima_lora_0"]["class_type"] == "LoraLoaderModelOnly"
    assert wf_an["7"]["inputs"]["sampler_name"] == "er_sde" and wf_an["7"]["inputs"]["cfg"] == 4.5
    assert wf_an["7"]["inputs"]["steps"] == 30 and wf_an["5"]["inputs"]["width"] == 896 and wf_an["5"]["inputs"]["height"] == 1152
    wf_an_ed, _ = build_anima_edit_workflow("sunset lighting", "src.png", mask_filename="m.png", mask_from_alpha=True, seed=13)
    assert wf_an_ed["24"]["class_type"] == "SetLatentNoiseMask" and wf_an_ed["7"]["inputs"]["latent_image"] == ["24", 0]

    # WAI-NSFW-Illustrious v17 (CheckpointLoaderSimple + CLIPSetLastLayer -2 + Euler a + full LoraLoader)
    wf_ill, _ = build_illustrious_t2i_workflow("1girl, shrine maiden", loras=["style.safetensors:0.8"], seed=13)
    assert wf_ill["4"]["inputs"]["ckpt_name"] == DEFAULT_ILLUSTRIOUS_CKPT
    assert wf_ill["14"]["class_type"] == "CLIPSetLastLayer" and wf_ill["14"]["inputs"]["stop_at_clip_layer"] == -2
    assert wf_ill["ill_lora_0"]["class_type"] == "LoraLoader"
    assert "masterpiece" in wf_ill["6"]["inputs"]["text"] and "censor" in wf_ill["7"]["inputs"]["text"]
    assert wf_ill["3"]["inputs"]["sampler_name"] == "euler_ancestral" and wf_ill["3"]["inputs"]["cfg"] == 5.5
    wf_ill_ed, _ = build_illustrious_edit_workflow("change hair color", "src.png", mask_filename="m.png", mask_from_alpha=False, seed=14)
    assert wf_ill_ed["23"]["class_type"] == "ImageToMask" and wf_ill_ed["3"]["inputs"]["latent_image"] == ["24", 0]

    # NoobAI-XL V-Pred 1.0 (CheckpointLoaderSimple + CLIPSetLastLayer -2 + v_prediction + full LoraLoader)
    wf_nb, _ = build_noobai_t2i_workflow("1girl, moonlit balcony", loras=["anime_style.safetensors:0.75"], seed=14)
    assert wf_nb["4"]["inputs"]["ckpt_name"] == DEFAULT_NOOBAI_CKPT
    assert wf_nb["14"]["class_type"] == "CLIPSetLastLayer" and wf_nb["14"]["inputs"]["stop_at_clip_layer"] == -2
    assert wf_nb["15"]["inputs"]["sampling"] == "v_prediction" and wf_nb["15"]["inputs"]["zsnr"] is True
    assert wf_nb["noob_lora_0"]["class_type"] == "LoraLoader"
    assert "masterpiece" in wf_nb["6"]["inputs"]["text"]
    assert wf_nb["3"]["inputs"]["sampler_name"] == "euler"
    assert wf_nb["3"]["inputs"]["cfg"] == 4.5 and wf_nb["3"]["inputs"]["steps"] == 30
    assert wf_nb["5"]["inputs"]["width"] == 832 and wf_nb["5"]["inputs"]["height"] == 1216
    wf_nb_ed, _ = build_noobai_edit_workflow("change dress", "src.png", mask_filename="m.png", mask_from_alpha=False, seed=16)
    assert wf_nb_ed["23"]["class_type"] == "ImageToMask" and wf_nb_ed["3"]["inputs"]["latent_image"] == ["24", 0]

    # Plan B Wan 2.2 14B MoE (Full FP16 I2V 20-step CFG 3.5 + Fast 4-step LightX2V CFG 1.0)
    wf_wan_hq, _, m_hq = build_wan22_video_workflow(
        "slow cinematic motion",
        image_filename="keyframe.png",
        precision="fp16",
        fast=False,
        loras=[{"name": "motion.safetensors", "strength": 0.8, "target": "both"}],
        seed=99,
    )
    assert m_hq["precision"] == "fp16" and m_hq["steps"] == 20 and m_hq["cfg"] == 3.5 and m_hq["frames"] == 81
    assert wf_wan_hq["95"]["inputs"]["unet_name"] == DEFAULT_WAN22_I2V_HIGH_FP16
    assert wf_wan_hq["96"]["inputs"]["unet_name"] == DEFAULT_WAN22_I2V_LOW_FP16
    assert wf_wan_hq["97_scale"]["class_type"] == "ImageScale"
    assert wf_wan_hq["98"]["class_type"] == "WanImageToVideo"
    assert wf_wan_hq["86"]["inputs"]["end_at_step"] == 10 and wf_wan_hq["85"]["inputs"]["start_at_step"] == 10
    assert "wan_hi_lora_0" in wf_wan_hq and "wan_lo_lora_0" in wf_wan_hq

    wf_wan_fast, _, m_fast = build_wan22_video_workflow("quick test", image_filename="k.png", fast=True, seed=100)
    assert m_fast["steps"] == 4 and m_fast["cfg"] == 1.0
    assert wf_wan_fast["101"]["inputs"]["lora_name"] == DEFAULT_WAN22_I2V_LORA_HIGH
    assert wf_wan_fast["102"]["inputs"]["lora_name"] == DEFAULT_WAN22_I2V_LORA_LOW

    wf_wan_anime_nsfw, _, m_ansfw = build_wan22_video_workflow(
        "anime girl dancing", image_filename="k.png", lora_preset="anime_nsfw", seed=102
    )
    assert m_ansfw["lora_preset"] == "anime_nsfw"
    hi_loras = [v["inputs"]["lora_name"] for k, v in sorted(wf_wan_anime_nsfw.items()) if k.startswith("wan_hi_lora_")]
    lo_loras = [v["inputs"]["lora_name"] for k, v in sorted(wf_wan_anime_nsfw.items()) if k.startswith("wan_lo_lora_")]
    assert hi_loras == [DEFAULT_WAN22_NSFW_LORA_HIGH]
    assert lo_loras == [DEFAULT_WAN22_NSFW_LORA_LOW, DEFAULT_WAN22_ANIME_LORA_LOW]
    assert "realistic" in wf_wan_anime_nsfw["89"]["inputs"]["text"]

    try:
        build_wan22_video_workflow("ocean waves", image_filename=None, seed=101)
        raise AssertionError("expected ValueError when calling Wan 2.2 without image_filename")
    except ValueError:
        pass

    print("COMFY_WORKFLOWS_SELF_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_self_test())
