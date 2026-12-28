#!/usr/bin/env python3
"""Colab G4 runtime bootstrapper for Basalt (main >= 0a7208ec7, v0.11.0+ with qwen4exp + museglimmer, --kv-pool floor, PR #4057 kernel fusion & single-slot wide speculative boost) + multi-tunnel mode (cf | ssh | both).

Features:
  - Hardware fuse verifying RTX PRO 6000 / Blackwell (sm_120)
  - Single-instance flock guard preventing duplicate parallel boots
  - Parallel Basalt `main` (>= 0a7208ec7, v0.11.0+ qwen4exp;museglimmer) source build + HuggingFace hf_xet model download
  - Zero mandatory Google Drive dependency (optional Drive cache / MODEL_SOURCE=drive fallback)
  - Tuned Basalt inference & cache settings (strictly WITHOUT --image-remote-only)
  - Decoupled tmux sessions (`basalt-server` and `cf-tunnel` / `ssh-tunnel`) enabling hot restarts
  - Supports `TUNNEL_MODE=cf` (Named Cloudflare Tunnel), `ssh` (VPS reverse SSH tunnel), and `both`
  - Writes `/content/work/.boot_ready` with `BOOT_NONCE` to prevent stale-tunnel false-ready
  - Supports `--restart-basalt-only`, `--rebuild-basalt`, `--attach-ssh`, and `--dry-run`
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional

WORK = Path(os.environ.get("COLAB_REMOTE_WORK", "/content/work"))
DEPLOY_DIR = Path(os.environ.get("COLAB_REMOTE_DIR", "/content/colab-g4-basalt"))
LOG_DIR = DEPLOY_DIR / "logs"
DRIVE_ROOT = Path("/content/drive/MyDrive")

MODEL_SOURCE = os.environ.get("MODEL_SOURCE", "hf").strip().lower()
MODEL_HF_REPO = os.environ.get(
    "MODEL_HF_REPO", "ukisai/Swift-Qwen4-35B-A3B-Basalt"
).strip()
MODEL_NAME = os.environ.get("MODEL_NAME", "Swift-Qwen4-35B-A3B-MXFP8.basalt").strip()
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "qwen4")
BOOT_NONCE = (
    os.environ.get("BOOT_NONCE", "").strip()
    or f"boot-{int(time.time())}-{os.getpid()}"
)


def log(msg: str) -> None:
    print(msg, flush=True)


def _parse_bool_env(env_name: str, default_val: bool) -> bool:
    raw = os.environ.get(env_name, "").strip().lower()
    if not raw:
        return default_val
    return raw not in ("0", "false", "no", "off")


def _to_int_or_none(val: str) -> Optional[int]:
    s = (val or "").strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _parse_nonneg_int(env_name: str, default_val: int, max_val: int = 0) -> int:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default_val
    try:
        val = int(raw)
    except ValueError as exc:
        raise SystemExit(f"[boot_g4] FATAL: {env_name}={raw!r} must be an integer") from exc
    if val < 0 or (max_val > 0 and val > max_val):
        bound = f"0..{max_val}" if max_val > 0 else ">= 0"
        raise SystemExit(f"[boot_g4] FATAL: {env_name}={val} out of range ({bound})")
    return val


def _parse_positive_int(env_name: str, default_val: int, max_val: int = 0) -> int:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default_val
    try:
        val = int(raw)
    except ValueError as exc:
        raise SystemExit(f"[boot_g4] FATAL: {env_name}={raw!r} must be an integer") from exc
    if val < 1 or (max_val > 0 and val > max_val):
        bound = f"1..{max_val}" if max_val > 0 else ">= 1"
        raise SystemExit(f"[boot_g4] FATAL: {env_name}={val} out of range ({bound})")
    return val


def _parse_nonneg_float_str(env_name: str, default_val: str) -> str:
    raw = os.environ.get(env_name, "").strip() or default_val
    try:
        val = float(raw)
    except ValueError as exc:
        raise SystemExit(f"[boot_g4] FATAL: {env_name}={raw!r} must be a number") from exc
    if val < 0:
        raise SystemExit(f"[boot_g4] FATAL: {env_name}={raw!r} must be >= 0")
    return f"{int(val)}" if val.is_integer() else f"{val:g}"


COMFYUI_ENABLED = _parse_bool_env("COMFYUI_ENABLED", False)
COMFYUI_PORT = _parse_positive_int("COMFYUI_PORT", 8188, max_val=65535)
COMFYUI_REPO = os.environ.get("COMFYUI_REPO", "https://github.com/Comfy-Org/ComfyUI").strip()
COMFYUI_REF = os.environ.get("COMFYUI_REF", "").strip()
COMFYUI_DIR = Path(os.environ.get("COMFYUI_DIR", str(WORK / "ComfyUI")))
COMFYUI_PACKS = os.environ.get("COMFYUI_PACKS", "all").strip().lower() or "all"
COMFYUI_ALLOW_MXFP8 = _parse_bool_env("COMFYUI_ALLOW_MXFP8", False)
COMFYUI_ALLOW_HIGHVRAM = _parse_bool_env("COMFYUI_ALLOW_HIGHVRAM", False)
COMFYUI_EXTRA_ARGS = os.environ.get("COMFYUI_EXTRA_ARGS", "").strip()
AUTO_PRUNE_INACTIVE_MODELS = _parse_bool_env("AUTO_PRUNE_INACTIVE_MODELS", True)

# On-demand Qwen3-ASR + Qwen3-TTS companion microservice (0 MiB VRAM at boot/idle)
AUDIO_ENABLED = _parse_bool_env("AUDIO_ENABLED", False)
AUDIO_PORT = _parse_positive_int("AUDIO_PORT", 18063, max_val=65535)
AUDIO_PACKS = os.environ.get("AUDIO_PACKS", "standard").strip().lower() or "standard"
AUDIO_RESIDENCY = os.environ.get("AUDIO_RESIDENCY", "ondemand").strip().lower() or "ondemand"
AUDIO_ALLOW_MXFP8 = _parse_bool_env("AUDIO_ALLOW_MXFP8", False)
AUDIO_ALLOW_COMFY_CO_RESIDENT = _parse_bool_env("AUDIO_ALLOW_COMFY_CO_RESIDENT", False)
AUDIO_IDLE_UNLOAD_SEC = _parse_nonneg_int("AUDIO_IDLE_UNLOAD_SEC", 120)
AUDIO_MIN_FREE_VRAM_MIB = _parse_nonneg_int("AUDIO_MIN_FREE_VRAM_MIB", 4608)
AUDIO_MODELS_DIR = Path(os.environ.get("AUDIO_MODELS_DIR", str(WORK / "audio_models")))

AUDIO_PACK_SPECS: dict[str, tuple[str, str, str, int]] = {
    # model_id: (hf_repo, local_dir_name, venv_kind, approx_bytes)
    "qwen3-asr": ("Qwen/Qwen3-ASR-1.7B", "Qwen3-ASR-1.7B", "asr", 4_400_000_000),
    "qwen3-tts": ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "Qwen3-TTS-12Hz-1.7B-CustomVoice", "tts", 4_500_000_000),
    "qwen3-tts-clone": ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "Qwen3-TTS-12Hz-1.7B-Base", "tts", 4_500_000_000),
    "qwen3-tts-design": ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "Qwen3-TTS-12Hz-1.7B-VoiceDesign", "tts", 4_500_000_000),
}
AUDIO_PACK_GROUPS: dict[str, tuple[str, ...]] = {
    "standard": ("qwen3-asr", "qwen3-tts", "qwen3-tts-clone"),
    "full": ("qwen3-asr", "qwen3-tts", "qwen3-tts-clone", "qwen3-tts-design"),
    "asr": ("qwen3-asr",),
    "tts": ("qwen3-tts", "qwen3-tts-clone"),
    "tts_basic": ("qwen3-tts",),
    "tts_design": ("qwen3-tts-design",),
}


def resolve_audio_packs(raw: str = AUDIO_PACKS) -> list[str]:
    text = (raw or "standard").strip().lower()
    if not text or text == "none":
        return []
    out: list[str] = []
    seen: set[str] = set()
    for part in text.split(","):
        p = part.strip()
        if not p or p == "none":
            continue
        if p in AUDIO_PACK_GROUPS:
            for item in AUDIO_PACK_GROUPS[p]:
                if item not in seen:
                    seen.add(item)
                    out.append(item)
        elif p in AUDIO_PACK_SPECS:
            if p not in seen:
                seen.add(p)
                out.append(p)
        else:
            raise SystemExit(
                f"[boot_g4] FATAL: invalid AUDIO_PACKS entry {p!r} "
                f"(expected standard, full, asr, tts, tts_basic, tts_design, or model IDs)"
            )
    return out

def infer_basalt_model_arch(model_name: str = MODEL_NAME, hf_repo: str = MODEL_HF_REPO) -> str:
    """Infer Basalt built-in architecture id (`museglimmer` or `qwen4exp`) from filename/repo."""
    combined = f"{model_name} {hf_repo}".lower()
    if "muse-glimmer" in combined or "museglimmer" in combined or "glimmer-1.5" in combined:
        return "museglimmer"
    return "qwen4exp"


def estimate_llm_vram_gib(model_name: str = MODEL_NAME, hf_repo: str = MODEL_HF_REPO) -> float:
    """Estimate steady-state LLM GPU weight VRAM footprint in GiB (mirrors Go cards_resources.go)."""
    arch = infer_basalt_model_arch(model_name, hf_repo)
    combined = f"{model_name} {hf_repo}".lower()
    is_mxfp8 = "mxfp8" in combined
    if arch == "museglimmer":
        return 30.5 if is_mxfp8 else 20.0
    return 57.6 if is_mxfp8 else 32.0


_KV_DTYPE_WHITELIST: dict[str, tuple[str, ...]] = {
    "museglimmer": ("fp16", "fp8", "int8", "nvfp4"),
    "qwen4exp": ("fp16", "int8", "nvfp4", "k8v4", "k8v5"),
}


def resolve_kv_dtype(raw_kv: str, model_arch: str = "qwen4exp") -> str:
    """Validate KV cache dtype against per-architecture whitelist, falling back to 'int8' on mismatch."""
    kv = (raw_kv or "").strip().lower() or "int8"
    allowed = _KV_DTYPE_WHITELIST.get(model_arch, _KV_DTYPE_WHITELIST["qwen4exp"])
    if kv not in allowed:
        log(
            f"[boot_g4] WARNING: BASALT_KV_DTYPE={raw_kv!r} is incompatible with arch {model_arch!r} "
            f"(allowed: {'|'.join(allowed)}); falling back to 'int8'"
        )
        return "int8"
    return kv


def resolve_vision_mode(
    raw_vision: str,
    *,
    model_arch: str = "qwen4exp",
    comfy_enabled: bool = False,
) -> str:
    """Resolve normalized --vision mode; museglimmer strictly permits only 'dynamic' or 'off'."""
    raw = (raw_vision or "").strip()
    low = raw.lower()
    if model_arch == "museglimmer":
        if not low:
            return "dynamic"
        if low not in ("dynamic", "off"):
            log(
                f"[boot_g4] WARNING: Muse Glimmer 1.5 only supports `--vision dynamic|off` "
                f"(coercing BASALT_VISION={raw!r} -> 'dynamic')"
            )
            return "dynamic"
        return low
    return low or ("dynamic" if comfy_enabled else "0")


MODEL_ARCH = infer_basalt_model_arch(MODEL_NAME, MODEL_HF_REPO)
MAX_CONTEXT = _parse_positive_int("BASALT_MAX_CONTEXT", 1048576)
_RAW_KV_DTYPE = os.environ.get("BASALT_KV_DTYPE", "").strip()
if not _RAW_KV_DTYPE:
    _RAW_KV_DTYPE = os.environ.get("BASALT_KV_CACHE", "int8").strip()
KV_DTYPE = resolve_kv_dtype(_RAW_KV_DTYPE, MODEL_ARCH)
BASALT_SINGLE_SLOT_BOOST = _parse_bool_env("BASALT_SINGLE_SLOT_BOOST", False)
BASALT_SPEC_RAW = os.environ.get("BASALT_SPEC", "").strip()
_RAW_VISION_MODE = os.environ.get("BASALT_VISION", "").strip()
VISION_MODE = resolve_vision_mode(_RAW_VISION_MODE, model_arch=MODEL_ARCH, comfy_enabled=COMFYUI_ENABLED)
PORT = _parse_positive_int("BASALT_PORT", 18060, max_val=65535)

# Active ComfyUI model packs (3 image packs: qwen_image_unc, qwen_image, noobai; 2 video packs: wan22_hq, ltx25_unc):
# (hf_repo, hf_path, relative_target_under_ComfyUI, approx_bytes)
COMFYUI_PACK_SPECS: dict[str, tuple[tuple[str, str, str, int], ...]] = {
    # Max-quality Wan 2.2 14B MoE I2V full FP16 (+ scaled FP8 UMT5 + official LightX2V 4-step LoRAs)
    "wan22_hq": (
        (
            "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors",
            "models/diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors",
            28_580_000_000,
        ),
        (
            "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors",
            "models/diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors",
            28_580_000_000,
        ),
        (
            "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            6_730_000_000,
        ),
        (
            "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "split_files/vae/wan_2.1_vae.safetensors",
            "models/vae/wan_2.1_vae.safetensors",
            254_000_000,
        ),
        (
            "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            "models/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            1_225_000_000,
        ),
        (
            "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            "models/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            1_225_000_000,
        ),
    ),
    # NoobAI-XL V-Pred 1.0 (anime flagship; Euler + v-prediction + ZSNR, full SDXL/Illustrious LoRA support)
    "noobai": (
        (
            "Laxhar/noobai-XL-Vpred-1.0",
            "NoobAI-XL-Vpred-v1.0.safetensors",
            "models/checkpoints/NoobAI-XL-Vpred-v1.0.safetensors",
            7_105_350_110,
        ),
    ),
    # Qwen-Image 2.1 Turbo BF16 (SFW flagship: crisp Chinese/English text rendering, T2I + native Edit)
    "qwen_image": (
        (
            "Comfy-Org/Qwen-Image-2.1",
            "diffusion_models/qwen_image_2.1_turbo_bf16.safetensors",
            "models/diffusion_models/qwen_image_2.1_turbo_bf16.safetensors",
            14_230_280_616,
        ),
        (
            "Comfy-Org/Qwen-Image-2.1",
            "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            "models/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            9_350_798_360,
        ),
        (
            "Comfy-Org/Qwen-Image-2.1",
            "vae/qwen_image_2.1_vae_bf16.safetensors",
            "models/vae/qwen_image_2.1_vae_bf16.safetensors",
            675_509_688,
        ),
    ),
    # Qwen-Image 2.1 Uncensored Omni BF16 + 4-step Turbo LoRA (public ungated, T2I + native Edit)
    "qwen_image_unc": (
        (
            "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
            "qwen-image-2.1-step90000-BF16/diffusion_pytorch_model.safetensors",
            "models/diffusion_models/chatrlabs_qwen_image21_step90000_bf16.safetensors",
            14_230_284_680,
        ),
        (
            "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
            "chatrlabs-omni-turbo-4step-fp32.safetensors",
            "models/loras/chatrlabs-omni-turbo-4step-fp32.safetensors",
            671_148_320,
        ),
        (
            "Comfy-Org/Qwen-Image-2.1",
            "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            "models/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            9_350_798_360,
        ),
        (
            "Comfy-Org/Qwen-Image-2.1",
            "vae/qwen_image_2.1_vae_bf16.safetensors",
            "models/vae/qwen_image_2.1_vae_bf16.safetensors",
            675_509_688,
        ),
    ),
    # LTX-2.5 Uncensored v1.1 FP8_scaled (public ungated, synced audio + video, 4-8 step DMD + Eros10 baked-in)
    "ltx25_unc": (
        (
            "ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8",
            "split/diffusion_models/ltx25_uncensored_v1.1-fp8_scaled.safetensors",
            "models/diffusion_models/ltx25_uncensored_v1.1-fp8_scaled.safetensors",
            21_473_651_432,
        ),
        (
            "ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8",
            "split/text_encoders/gemma4_12b_ltx25_uncensored-int8.safetensors",
            "models/text_encoders/gemma4_12b_ltx25_uncensored-int8.safetensors",
            13_157_517_698,
        ),
        (
            "ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8",
            "split/vae/ltx25_uncensored_video_vae.safetensors",
            "models/vae/ltx25_uncensored_video_vae.safetensors",
            1_472_223_346,
        ),
        (
            "ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8",
            "split/vae/ltx25_uncensored_audio_vae.safetensors",
            "models/vae/ltx25_uncensored_audio_vae.safetensors",
            364_866_540,
        ),
        (
            "ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8",
            "split/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "models/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            995_778_752,
        ),
        (
            "ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8",
            "split/latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors",
            "models/latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors",
            261_944_000,
        ),
    ),
}

COMFYUI_META_PACKS: dict[str, tuple[str, ...]] = {
    "all": ("qwen_image", "ltx25_unc"),
    "adult_omni": ("qwen_image_unc", "ltx25_unc"),
    "omni_img": ("qwen_image_unc", "noobai"),
    "adult": ("qwen_image_unc", "noobai", "wan22_hq"),
    "adult_fp8": ("qwen_image_unc", "noobai", "wan22_hq"),
    "adult_img": ("qwen_image_unc", "noobai"),
    # Plan C / D share Wan 2.2 FP16 with Plan B. They do not download a second video stack.
    "anime": ("noobai", "wan22_hq"),
    "photo": ("qwen_image_unc", "wan22_hq"),
}

# Legacy removed packs mapped to their current replacements for backward-compatible .env / state migration.
COMFYUI_LEGACY_PACK_MAP: dict[str, str] = {
    "krea2": "qwen_image",
    "zimage": "qwen_image",
    "chroma": "qwen_image_unc",
    "illustrious": "noobai",
    "anima": "noobai",
    "ltx25": "ltx25_unc",
    "wan22_fp8": "wan22_hq",
}

_COMFYUI_IMAGE_PACKS = ("qwen_image_unc", "qwen_image", "noobai")

# Optional comma-separated HuggingFace LoRAs to stage into ComfyUI/models/loras/
# Strict format: "owner/repo:path/to/lora.safetensors"
COMFYUI_EXTRA_LORAS = os.environ.get("COMFYUI_EXTRA_LORAS", "").strip()


def resolve_comfyui_packs(raw: str = COMFYUI_PACKS) -> tuple[str, ...]:
    """Parse COMFYUI_PACKS into canonical pack names or empty tuple for 'none'."""
    norm = (raw or "all").strip().lower()
    if norm == "none":
        return ()
    if norm in COMFYUI_META_PACKS:
        return COMFYUI_META_PACKS[norm]
    chosen: list[str] = []
    for part in norm.split(","):
        p = part.strip()
        if not p or p == "none":
            continue
        p = COMFYUI_LEGACY_PACK_MAP.get(p, p)
        if p in COMFYUI_META_PACKS:
            for sub in COMFYUI_META_PACKS[p]:
                if sub not in chosen:
                    chosen.append(sub)
            continue
        if p not in COMFYUI_PACK_SPECS:
            valid = sorted(list(COMFYUI_META_PACKS.keys()) + list(COMFYUI_PACK_SPECS.keys()) + ["none"])
            raise SystemExit(
                f"[boot_g4] FATAL: invalid COMFYUI_PACKS={raw!r} (expected comma-separated values from {valid})"
            )
        if p not in chosen:
            chosen.append(p)
    return tuple(chosen)


def _is_heavy_video_pack(raw: str = COMFYUI_PACKS) -> bool:
    """Return True when active ComfyUI packs include Wan 2.2 14B (FP16 or FP8) requiring extra VRAM floor."""
    if not COMFYUI_ENABLED:
        return False
    try:
        return "wan22_hq" in resolve_comfyui_packs(raw)
    except SystemExit:
        return False


def _is_wan_720_profile(raw: str = COMFYUI_PACKS) -> bool:
    """Plan C/D Wan canvas is 720p (52 GiB reserve): wan22_hq with no other video pack and <=1 image pack.

    Dual-image + Wan (`adult` = qwen_image_unc + noobai + wan22_hq) stays at 480p (42 GiB reserve).
    """
    if not COMFYUI_ENABLED:
        return False
    try:
        packs = resolve_comfyui_packs(raw)
    except SystemExit:
        return False
    if "wan22_hq" not in packs:
        return False
    if "ltx25_unc" in packs:
        return False
    img_count = sum(1 for p in packs if p in _COMFYUI_IMAGE_PACKS)
    return img_count <= 1


COMFYUI_HEAVY_VIDEO = _is_heavy_video_pack(COMFYUI_PACKS)
COMFYUI_WAN_720 = _is_wan_720_profile(COMFYUI_PACKS)

LLAMA_RAG_ENABLED = _parse_bool_env("LLAMA_RAG_ENABLED", True)
LLAMA_RAG_PROFILE_RAW = os.environ.get("LLAMA_RAG_PROFILE", "auto").strip().lower() or "auto"
LLAMA_RAG_PROFILE = LLAMA_RAG_PROFILE_RAW
if (COMFYUI_HEAVY_VIDEO or COMFYUI_WAN_720) and LLAMA_RAG_PROFILE == "full":
    log(
        "[boot_g4] WARNING: LLAMA_RAG_PROFILE=full (~10.5 GiB Q8_0) with heavy video ComfyUI "
        "would overcommit GPU VRAM; coercing LLAMA_RAG_PROFILE to 'compact'"
    )
    LLAMA_RAG_PROFILE = "compact"
LLAMA_RAG_COMPACT = (LLAMA_RAG_PROFILE == "compact") or (
    LLAMA_RAG_PROFILE == "auto" and COMFYUI_ENABLED
)

BASALT_INTERNAL_PORT = _parse_positive_int("BASALT_INTERNAL_PORT", 18069, max_val=65535)
LLAMA_EMBED_PORT = _parse_positive_int("LLAMA_EMBED_PORT", 18061, max_val=65535)
LLAMA_RERANK_PORT = _parse_positive_int("LLAMA_RERANK_PORT", 18062, max_val=65535)
LLAMA_CPP_REPO = os.environ.get("LLAMA_CPP_REPO", "https://github.com/ggml-org/llama.cpp").strip()
LLAMA_EMBED_HF_REPO = os.environ.get(
    "LLAMA_EMBED_HF_REPO", "Qwen/Qwen3-Embedding-4B-GGUF"
).strip()
LLAMA_EMBED_MODEL = os.environ.get(
    "LLAMA_EMBED_MODEL",
    "Qwen3-Embedding-4B-Q6_K.gguf" if LLAMA_RAG_COMPACT else "Qwen3-Embedding-4B-Q8_0.gguf",
).strip()
LLAMA_EMBED_ALIAS = os.environ.get("LLAMA_EMBED_ALIAS", "qwen3-embed").strip() or "qwen3-embed"
LLAMA_RERANK_HF_REPO = os.environ.get(
    "LLAMA_RERANK_HF_REPO", "Voodisss/Qwen3-Reranker-4B-GGUF-llama_cpp"
).strip()
LLAMA_RERANK_MODEL = os.environ.get(
    "LLAMA_RERANK_MODEL",
    "Qwen3-Reranker-4B-Q6_K.gguf" if LLAMA_RAG_COMPACT else "Qwen3-Reranker-4B-Q8_0.gguf",
).strip()
LLAMA_RERANK_ALIAS = os.environ.get("LLAMA_RERANK_ALIAS", "qwen3-rerank").strip() or "qwen3-rerank"
LLAMA_CTX_SIZE = _parse_positive_int("LLAMA_CTX_SIZE", 8192 if LLAMA_RAG_COMPACT else 32768)
LLAMA_BATCH_SIZE = _parse_positive_int("LLAMA_BATCH_SIZE", 4096 if LLAMA_RAG_COMPACT else 8192)
LLAMA_UBATCH_SIZE = _parse_positive_int("LLAMA_UBATCH_SIZE", 4096 if LLAMA_RAG_COMPACT else 8192)
LLAMA_PARALLEL = _parse_positive_int("LLAMA_PARALLEL", 2 if LLAMA_RAG_COMPACT else 4)

# Resident Qwen3-ASR / Qwen3-TTS workers pin ~4.3 GiB each on the GPU before basalt-server starts.
# When that becomes physically incompatible with Basalt working VRAM / RAG / ComfyUI reserve,
# auto-fallback to on-demand (never brick the deploy); overrides can force resident intentionally.
AUDIO_MODEL_RESIDENT_GIB = 4.3
AUDIO_WORKING_VRAM_MIN_GIB = 16.0
_AUDIO_RESIDENCY_DESIRED = AUDIO_RESIDENCY


def _probe_total_vram_gib(default_gib: float = 95.6) -> float:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode == 0 and (proc.stdout or "").strip():
            first = (proc.stdout or "").strip().splitlines()[0].split(",")[0].strip()
            total_mib = float(first)
            if total_mib > 1024:
                return total_mib / 1024.0
    except Exception:
        pass
    return default_gib


def resolve_audio_residency(
    residency: str,
    models: list[str],
    *,
    comfy_enabled: bool,
    heavy_video: bool,
    wan_720: bool,
    rag_enabled: bool,
    rag_compact: bool,
    is_mxfp8: bool,
    allow_mxfp8: bool = False,
    allow_comfy: bool = False,
    total_vram_gib: float = 95.6,
    basalt_vram_gib: Optional[float] = None,
) -> tuple[str, str]:
    """Return (effective residency, note). Downgrades resident->ondemand when the physical
    VRAM budget cannot also keep Basalt working VRAM and ComfyUI's calibrated reserve."""
    if residency != "resident":
        return residency, ""
    audio_gib = len(models) * AUDIO_MODEL_RESIDENT_GIB
    basalt_gib = basalt_vram_gib if basalt_vram_gib is not None else (57.6 if is_mxfp8 else 32.0)
    rag_gib = (7.5 if rag_compact else 10.5) if rag_enabled else 0.0
    comfy_reserve_gib = 0.0
    if comfy_enabled:
        if wan_720:
            comfy_reserve_gib = 42.0 if rag_enabled else 52.0
        elif heavy_video:
            comfy_reserve_gib = 36.0 if rag_enabled else 42.0
        else:
            comfy_reserve_gib = 28.0 if rag_enabled else 32.0
    remaining = total_vram_gib - basalt_gib - rag_gib - comfy_reserve_gib - audio_gib
    if remaining + 1e-6 >= AUDIO_WORKING_VRAM_MIN_GIB:
        return residency, ""
    detail = (
        f"estimated VRAM {total_vram_gib:.1f} GiB - model {basalt_gib:.1f} - RAG {rag_gib:.1f} "
        f"- ComfyUI reserve {comfy_reserve_gib:.1f} - resident audio {audio_gib:.1f} "
        f"({len(models)}×{AUDIO_MODEL_RESIDENT_GIB:.1f} GiB) = {remaining:.1f} GiB "
        f"< required {AUDIO_WORKING_VRAM_MIN_GIB:.1f} GiB for KV/activations"
    )
    overridden = True
    if is_mxfp8 and not allow_mxfp8:
        overridden = False
    if comfy_enabled and not allow_comfy:
        overridden = False
    if overridden and (is_mxfp8 or comfy_enabled):
        return residency, f"forced resident by override env (risky / may OOM or crowd out ComfyUI): {detail}"
    if comfy_enabled:
        hint = "disable ComfyUI, use ondemand, or set AUDIO_ALLOW_COMFY_CO_RESIDENT=1"
    elif is_mxfp8:
        hint = "switch to NVFP4, use ondemand, or set AUDIO_ALLOW_MXFP8=1"
    else:
        hint = "use ondemand or reduce AUDIO_PACKS"
    return "ondemand", f"{detail}; {hint}"


if AUDIO_ENABLED and AUDIO_RESIDENCY == "resident":
    _eff_residency, _residency_note = resolve_audio_residency(
        AUDIO_RESIDENCY,
        resolve_audio_packs(AUDIO_PACKS),
        comfy_enabled=COMFYUI_ENABLED,
        heavy_video=COMFYUI_HEAVY_VIDEO,
        wan_720=COMFYUI_WAN_720,
        rag_enabled=LLAMA_RAG_ENABLED,
        rag_compact=LLAMA_RAG_COMPACT,
        is_mxfp8=("mxfp8" in MODEL_NAME.lower() or "mxfp8" in MODEL_HF_REPO.lower()),
        allow_mxfp8=AUDIO_ALLOW_MXFP8,
        allow_comfy=AUDIO_ALLOW_COMFY_CO_RESIDENT,
        total_vram_gib=_probe_total_vram_gib(),
        basalt_vram_gib=estimate_llm_vram_gib(MODEL_NAME, MODEL_HF_REPO),
    )
    if _eff_residency != AUDIO_RESIDENCY:
        log(f"[boot_g4] WARNING: AUTO-FALLBACK AUDIO_RESIDENCY=resident -> ondemand: {_residency_note}")
        AUDIO_RESIDENCY = _eff_residency
    elif _residency_note:
        log(f"[boot_g4] WARNING: {_residency_note}")

# Empirically calibrated on RTX PRO 6000 Blackwell (94.97 GiB VRAM):
# - Plan A (Krea-2 + LTX-2.5): reserve 28672 MiB (28 GiB w/ RAG; 32768 w/o RAG) -> 10240/10240 GPU experts + 4M nvfp4 KV
# - Plan B (Adult Max-Quality w/ full FP16 Wan 2.2 14B): Basalt yields extra VRAM floor -> 43008 MiB (42 GiB w/o RAG;
#   36864 w/ RAG) + max-running 2 so FP16 14B video never OOMs even under active long-context LLM sessions.
# - Plan C/D (NoobAI or Chroma + Wan FP16 720p): 53248 MiB (52 GiB) with RAG off and max-running 1.
#   80 GiB no-offload is the dedicated-GPU figure; the 34 GiB LLM stays loaded on this card.
if not COMFYUI_ENABLED:
    # Resident audio models pin VRAM before basalt-server launches, so no dynamic reserve is needed;
    # on-demand audio spawns GPU workers after basalt-server, so reserve 6 GiB headroom.
    _DEFAULT_VRAM_RESERVE_MIB = 6144 if (AUDIO_ENABLED and AUDIO_RESIDENCY != "resident") else 0
elif COMFYUI_WAN_720:
    _DEFAULT_VRAM_RESERVE_MIB = 43008 if LLAMA_RAG_ENABLED else 53248
elif COMFYUI_HEAVY_VIDEO:
    _DEFAULT_VRAM_RESERVE_MIB = 36864 if LLAMA_RAG_ENABLED else 43008
else:
    _DEFAULT_VRAM_RESERVE_MIB = 28672 if LLAMA_RAG_ENABLED else 32768

BASALT_VRAM_RESERVE_MIB = _parse_nonneg_int("BASALT_VRAM_RESERVE_MIB", _DEFAULT_VRAM_RESERVE_MIB)
BASALT_RAM_RESERVE_MIB = _parse_nonneg_int("BASALT_RAM_RESERVE_MIB", 24576 if COMFYUI_HEAVY_VIDEO else (20480 if COMFYUI_ENABLED else 0))
BASALT_CONVERSATION_CACHE_MIN_FREE_MIB = _parse_nonneg_int(
    "BASALT_CONVERSATION_CACHE_MIN_FREE_MIB", 24576 if COMFYUI_HEAVY_VIDEO else (20480 if COMFYUI_ENABLED else 0)
)
COMFYUI_RESERVE_VRAM = _parse_nonneg_float_str(
    "COMFYUI_RESERVE_VRAM",
    ("4" if LLAMA_RAG_ENABLED else "3")
    if COMFYUI_WAN_720
    else (("6" if LLAMA_RAG_ENABLED else "4") if COMFYUI_HEAVY_VIDEO else ("6" if LLAMA_RAG_ENABLED else "8")),
)
BASALT_GATEWAY_ENABLED = _parse_bool_env("BASALT_GATEWAY_ENABLED", True)

_RE_BASALT_KV_POOL = re.compile(r"^(?:on|off|full|[1-9][0-9]{0,11}[kKM]?)$")


def resolve_default_kv_pool(
    *,
    comfy_enabled: bool,
    heavy_video: bool,
    rag_enabled: bool,
    kv_dtype: str,
    max_context: int,
    max_running: int,
    wan_720: bool = False,
    audio_enabled: bool = False,
) -> str:
    """Resolve the pre-held Basalt `--kv-pool` floor (KvReservoir) for co-residency safety.

    When ComfyUI or on-demand Audio is co-resident, it legitimately consumes VRAM inside
    Basalt's `vram-reserve-mib` headroom during generation, driving Basalt's signed
    `live_free - vram_reserve_mib` negative. Without a pre-held KV floor
    (`--kv-pool N`, Basalt >= 61136cc / e9273b75d), every elastic KV grow fails with HTTP 400.
    Pre-holding a floor out of the idle surplus ABOVE `vram-reserve-mib` lets `kv_fit_side`
    satisfy grows with `add == 0` while leaving all 10,240 GPU experts and co-tenant reserves intact.
    """
    if not comfy_enabled and not audio_enabled:
        return "on"
    kv = (kv_dtype or "int8").strip().lower()
    if kv in ("nvfp4", "q4_0"):
        tier = "q4"
    elif kv in ("k8v4", "k8v5"):
        tier = "k8v"
    elif kv in ("int8", "fp8"):
        tier = "int8"
    else:
        tier = "fp16"

    if not comfy_enabled and audio_enabled:
        table = {"q4": 1048576, "k8v": 1048576, "int8": 1048576, "fp16": 524288}
    elif heavy_video and wan_720:
        # Half of the Plan B floor so the extra GiB can sit in the 52 GiB Comfy slice.
        table = (
            {"q4": 393216, "k8v": 262144, "int8": 196608, "fp16": 131072}
            if rag_enabled
            else {"q4": 524288, "k8v": 393216, "int8": 262144, "fp16": 131072}
        )
    elif heavy_video:
        table = (
            {"q4": 786432, "k8v": 524288, "int8": 393216, "fp16": 196608}
            if rag_enabled
            else {"q4": 1048576, "k8v": 786432, "int8": 524288, "fp16": 262144}
        )
    else:
        table = (
            {"q4": 1048576, "k8v": 1048576, "int8": 786432, "fp16": 393216}
            if rag_enabled
            else {"q4": 1048576, "k8v": 1048576, "int8": 1048576, "fp16": 524288}
        )
    target = table[tier]
    slots = max(1, int(max_running))
    ctx = max(256, int(max_context))
    cap = slots * ctx
    clamped = min(target, cap)
    # Align down to Basalt's 256-cell KV page grid (minimum 256).
    aligned = max(256, (clamped // 256) * 256)
    return str(aligned)


def parse_kv_pool_setting(
    raw: Optional[str],
    *,
    comfy_enabled: bool = COMFYUI_ENABLED,
    heavy_video: bool = COMFYUI_HEAVY_VIDEO,
    wan_720: bool = COMFYUI_WAN_720,
    rag_enabled: bool = LLAMA_RAG_ENABLED,
    audio_enabled: bool = (AUDIO_ENABLED and AUDIO_RESIDENCY != "resident"),
    kv_dtype: str = KV_DTYPE,
    max_context: int = MAX_CONTEXT,
    max_running: int = 2,
) -> str:
    """Validate explicit BASALT_KV_POOL override or resolve the calibrated auto default."""
    s = (raw or "").strip()
    if not s or s.lower() == "auto":
        return resolve_default_kv_pool(
            comfy_enabled=comfy_enabled,
            heavy_video=heavy_video,
            wan_720=wan_720,
            rag_enabled=rag_enabled,
            audio_enabled=audio_enabled,
            kv_dtype=kv_dtype,
            max_context=max_context,
            max_running=max_running,
        )
    low = s.lower()
    if low == "full":
        if comfy_enabled:
            clamped = resolve_default_kv_pool(
                comfy_enabled=comfy_enabled,
                heavy_video=heavy_video,
                wan_720=wan_720,
                rag_enabled=rag_enabled,
                kv_dtype=kv_dtype,
                max_context=max_context,
                max_running=max_running,
            )
            log(
                f"[boot_g4] WARNING: BASALT_KV_POOL=full would starve ComfyUI co-residency VRAM; "
                f"auto-clamping to {clamped}"
            )
            return clamped
        return "full"
    if low in ("on", "off"):
        return low
    if not _RE_BASALT_KV_POOL.match(s):
        raise SystemExit(
            f"[boot_g4] FATAL: invalid BASALT_KV_POOL={raw!r} "
            "(expected 'auto', 'on', 'full', 'off', or a token count like 524288, 512k, 1M)"
        )
    return s


def resolve_effective_spec(
    model_arch: str = MODEL_ARCH,
    *,
    max_running: int = 16,
    raw_spec: str = BASALT_SPEC_RAW,
) -> str:
    """Resolve optional `--spec` width for Basalt speculative decoding / single-slot wide verification.

    - Explicit BASALT_SPEC always wins (clamped per arch so engine never exits with invalid flag width:
      museglimmer max kRows=16, qwen4exp max --spec=32).
    - In single-slot mode (`max_running <= 1`), automatically unlocks Basalt v0.11.0+ wide verification:
      * qwen4exp: `--spec 32` (PR #3946: 32-row repeating/series verification alongside 8-row DFlash 2)
      * museglimmer: `--spec 16` (PR #3855: lone slot at kRows=16 automatically unlocks 32/64-row wide verification)
    """
    s = (raw_spec or "").strip()
    if s:
        try:
            val = int(s)
        except ValueError as exc:
            raise SystemExit(f"[boot_g4] FATAL: BASALT_SPEC={raw_spec!r} must be an integer") from exc
        if val < 0 or val > 64:
            raise SystemExit(f"[boot_g4] FATAL: BASALT_SPEC={val} out of range (0..64)")
        if model_arch == "museglimmer" and val > 16:
            log(f"[boot_g4] NOTE: clamping BASALT_SPEC={val} -> 16 for museglimmer (kRows=16; single-slot auto-verifies 32/64 rows)")
            return "16"
        if model_arch == "qwen4exp" and val > 32:
            log(f"[boot_g4] NOTE: clamping BASALT_SPEC={val} -> 32 for qwen4exp (max supported --spec width is 32)")
            return "32"
        return str(val)
    if max_running <= 1:
        return "16" if model_arch == "museglimmer" else "32"
    return ""


def resolve_effective_max_running(
    *,
    raw_max_running: Optional[str] = None,
    single_slot_boost: bool = BASALT_SINGLE_SLOT_BOOST,
    comfy_enabled: bool = COMFYUI_ENABLED,
    heavy_video: bool = COMFYUI_HEAVY_VIDEO,
    wan_720: bool = COMFYUI_WAN_720,
    warn: bool = True,
) -> int:
    """Resolve effective Basalt --max-running; single_slot_boost=1 forcibly overrides to 1."""
    default_val = (
        1
        if (single_slot_boost or wan_720)
        else (2 if heavy_video else (4 if comfy_enabled else 16))
    )
    raw = (
        os.environ.get("BASALT_MAX_RUNNING", "")
        if raw_max_running is None
        else raw_max_running
    ).strip()
    if not raw:
        eff = default_val
    else:
        try:
            eff = int(raw)
        except ValueError as exc:
            raise SystemExit(f"[boot_g4] FATAL: BASALT_MAX_RUNNING={raw!r} must be an integer") from exc
        if eff < 1:
            raise SystemExit(f"[boot_g4] FATAL: BASALT_MAX_RUNNING={eff} out of range (>= 1)")
    if single_slot_boost and eff != 1:
        if warn:
            log(
                f"[boot_g4] WARNING: BASALT_SINGLE_SLOT_BOOST=1 overrides BASALT_MAX_RUNNING={eff} -> 1 "
                "so single-slot wide speculative verification takes effect"
            )
        return 1
    return eff


_EFFECTIVE_MAX_RUNNING_INT = resolve_effective_max_running(warn=True)
BASALT_KV_POOL = parse_kv_pool_setting(
    os.environ.get("BASALT_KV_POOL"),
    comfy_enabled=COMFYUI_ENABLED,
    heavy_video=COMFYUI_HEAVY_VIDEO,
    wan_720=COMFYUI_WAN_720,
    rag_enabled=LLAMA_RAG_ENABLED,
    kv_dtype=KV_DTYPE,
    max_context=MAX_CONTEXT,
    max_running=_EFFECTIVE_MAX_RUNNING_INT,
)


def gateway_enabled(
    rag_enabled: bool = LLAMA_RAG_ENABLED,
    comfy_enabled: bool = COMFYUI_ENABLED,
    gateway_pref: bool = BASALT_GATEWAY_ENABLED,
    audio_enabled: bool = AUDIO_ENABLED,
) -> bool:
    """Return True when the unified single-port gateway must front Basalt on PORT."""
    return bool(gateway_pref or rag_enabled or comfy_enabled or audio_enabled)


def basalt_listen_port(
    rag_enabled: bool = LLAMA_RAG_ENABLED,
    comfy_enabled: bool = COMFYUI_ENABLED,
    audio_enabled: bool = AUDIO_ENABLED,
) -> int:
    """Return the local loopback port where Basalt itself should listen."""
    return BASALT_INTERNAL_PORT if gateway_enabled(rag_enabled, comfy_enabled, audio_enabled=audio_enabled) else PORT


def validate_rag_ports(
    rag_enabled: bool = LLAMA_RAG_ENABLED,
    comfy_enabled: bool = COMFYUI_ENABLED,
    audio_enabled: bool = AUDIO_ENABLED,
) -> None:
    """Reject duplicate loopback port bindings across gateway, Basalt, RAG, ComfyUI, and Audio."""
    if not gateway_enabled(rag_enabled, comfy_enabled, audio_enabled=audio_enabled):
        return
    ports: dict[str, int] = {
        "BASALT_PORT (gateway)": PORT,
        "BASALT_INTERNAL_PORT": BASALT_INTERNAL_PORT,
    }
    if rag_enabled:
        ports["LLAMA_EMBED_PORT"] = LLAMA_EMBED_PORT
        ports["LLAMA_RERANK_PORT"] = LLAMA_RERANK_PORT
    if comfy_enabled:
        ports["COMFYUI_PORT"] = COMFYUI_PORT
    if audio_enabled:
        ports["AUDIO_PORT"] = AUDIO_PORT
    seen: dict[int, str] = {}
    for label, port_num in ports.items():
        if port_num in seen:
            raise SystemExit(
                f"[boot_g4] FATAL: port conflict on {port_num} between {seen[port_num]} and {label}"
            )
        seen[port_num] = label


def validate_audio_config() -> None:
    if not AUDIO_ENABLED:
        return
    if AUDIO_RESIDENCY not in ("ondemand", "resident"):
        raise SystemExit(
            f"[boot_g4] FATAL: invalid AUDIO_RESIDENCY={AUDIO_RESIDENCY!r} (expected 'ondemand' or 'resident')"
        )
    models = resolve_audio_packs(AUDIO_PACKS)
    if not models:
        raise SystemExit(f"[boot_g4] FATAL: AUDIO_ENABLED=1 but AUDIO_PACKS={AUDIO_PACKS!r} resolved to no models")
    is_mxfp8 = "mxfp8" in MODEL_NAME.lower() or "mxfp8" in MODEL_HF_REPO.lower()
    if _AUDIO_RESIDENCY_DESIRED != AUDIO_RESIDENCY:
        log(
            f"[boot_g4] NOTE: AUDIO_RESIDENCY desired={_AUDIO_RESIDENCY_DESIRED} effective={AUDIO_RESIDENCY} "
            "(auto-fallback applied; TG Bot will show pending-change drift until desired matches)"
        )
    elif AUDIO_RESIDENCY == "ondemand" and is_mxfp8 and LLAMA_RAG_ENABLED:
        log(
            "[boot_g4] NOTE: MXFP8 + RAG + on-demand audio uses ~80 GiB at full 1M KV; "
            "monitor free VRAM if TTS/ASR runs alongside long-context chat."
        )


def validate_comfyui_config() -> None:
    """Validate ComfyUI pack names, RAG profile, and co-residency VRAM safety guard."""
    if LLAMA_RAG_PROFILE_RAW not in ("auto", "full", "compact"):
        raise SystemExit(
            f"[boot_g4] FATAL: invalid LLAMA_RAG_PROFILE={LLAMA_RAG_PROFILE_RAW!r} "
            "(expected 'auto', 'full', or 'compact')"
        )
    if not COMFYUI_ENABLED:
        return
    _ = resolve_comfyui_packs(COMFYUI_PACKS)
    if (not COMFYUI_ALLOW_MXFP8) and MODEL_ARCH != "museglimmer" and ("mxfp8" in MODEL_NAME.lower() or "mxfp8" in MODEL_HF_REPO.lower()):
        raise SystemExit(
            "[boot_g4] FATAL: COMFYUI_ENABLED=1 is incompatible with MXFP8 weights (~57.6 GiB VRAM). "
            "Switch to NVFP4 (e.g. CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt / "
            "Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt, "
            "CreeJee/Swift-Qwen4-35B-A3B-Heretic-Cyber-Multilingual-Fix-Basalt / "
            "Swift-Qwen4-35B-A3B-Heretic-Cyber-NVFP4-Q8PLE-Multilingual-Fix.basalt, "
            "nokeepai/Muse-Glimmer-1.5-30B-Unbound-Basalt / Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt, or "
            "ukisai/Swift-Qwen4-35B-A3B-Basalt / Swift-Qwen4-35B-A3B-NVFP4.basalt) or set COMFYUI_ALLOW_MXFP8=1 to override."
        )


def _vision_json_value(mode: str) -> object:
    """Convert numeric GPU indices to JSON ints while keeping string modes ('dynamic', 'cpu', 'off')."""
    norm = (mode or "0").strip()
    if norm.isdigit():
        return int(norm)
    return norm

PUBLIC_HOST = os.environ.get("PUBLIC_HOST", "your-domain.example.com")
PUBLIC_URL = os.environ.get("PUBLIC_URL", f"https://{PUBLIC_HOST}")
TUNNEL_MODE = os.environ.get("TUNNEL_MODE", "cf").strip().lower()
ALLOWED_HOSTS_RAW = (
    os.environ.get("ALLOWED_HOSTS", "").strip()
    or f"{PUBLIC_HOST},127.0.0.1,localhost"
)

_APT_LOCK = threading.Lock()
_APT_UPDATED = False
_HF_TOOL_LOCK = threading.Lock()
_HF_TOOLING_CACHE: Optional[tuple[Optional[str], str]] = None
_HF_PROBE_LOCK = threading.Lock()
_HF_PROBE_CACHE: dict[tuple[str, str], tuple[Optional[int], int]] = {}
_COMFY_REPO_LOCK = threading.Lock()
_VENV_LOCK = threading.Lock()
_ENV_INSTALL_LOCK = threading.RLock()
_CHILD_PGIDS_LOCK = threading.Lock()
_ACTIVE_CHILD_PGIDS: set[int] = set()
_APT_BIN_MAP = {
    "ninja-build": "ninja",
    "openssh-client": "ssh",
}
_APT_LIB_PACKAGES = {"libsox-fmt-all"}
HF_DOWNLOAD_STALL_SEC = _parse_positive_int("HF_DOWNLOAD_STALL_SEC", 300)
HF_DOWNLOAD_RETRIES = _parse_positive_int("HF_DOWNLOAD_RETRIES", 3)
HF_DOWNLOAD_PROGRESS_SEC = _parse_positive_int("HF_DOWNLOAD_PROGRESS_SEC", 20)
HF_DOWNLOAD_MIN_DELTA_BYTES = 1024 * 1024


def _kill_pgid(
    pgid: int,
    grace_sec: float = 3.0,
    proc: Optional[subprocess.Popen[object]] = None,
) -> None:
    if pgid <= 0:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return
    deadline = time.monotonic() + max(grace_sec, 0.1)
    while time.monotonic() < deadline:
        # Reap zombie direct children so os.killpg(pgid, 0) observes immediate exit instead of spinning grace_sec.
        if proc is not None:
            proc.poll()
        else:
            with contextlib.suppress(ChildProcessError, OSError):
                os.waitpid(pgid, os.WNOHANG)
        with contextlib.suppress(ChildProcessError, OSError):
            os.waitpid(-pgid, os.WNOHANG)
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        except (PermissionError, OSError):
            break
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    if proc is not None:
        with contextlib.suppress(Exception):
            proc.poll()
    else:
        with contextlib.suppress(ChildProcessError, OSError):
            os.waitpid(pgid, os.WNOHANG)


def _cleanup_active_children(*, from_signal: bool = False) -> None:
    acquired = _CHILD_PGIDS_LOCK.acquire(blocking=not from_signal)
    if acquired:
        try:
            pgids: tuple[int, ...] = tuple(_ACTIVE_CHILD_PGIDS)
            if not from_signal:
                _ACTIVE_CHILD_PGIDS.clear()
        finally:
            _CHILD_PGIDS_LOCK.release()
    else:
        pgids = ()
        for _ in range(4):
            try:
                pgids = tuple(_ACTIVE_CHILD_PGIDS)
                break
            except RuntimeError:
                continue
    for pgid in pgids:
        _kill_pgid(pgid, grace_sec=1.5)


def _run_timed_pg(
    cmd: list[str],
    *,
    timeout_sec: float,
    env: Optional[dict[str, str]] = None,
    cwd: Optional[str] = None,
    check: bool = True,
) -> int:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        env=env,
        cwd=cwd,
        start_new_session=True,
    )
    with _CHILD_PGIDS_LOCK:
        _ACTIVE_CHILD_PGIDS.add(proc.pid)
    try:
        rc = proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        _kill_pgid(proc.pid, proc=proc)
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        with _CHILD_PGIDS_LOCK:
            _ACTIVE_CHILD_PGIDS.discard(proc.pid)
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc
_RE_SSH_HOST = re.compile(r"^[A-Za-z0-9._:\[\]-]+$")
_RE_SSH_USER = re.compile(r"^[A-Za-z0-9._-]+$")
_RE_SSH_BIND = re.compile(r"^[A-Za-z0-9._:\[\]*-]+$")
_RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")

BASALT_REPO = os.environ.get("BASALT_REPO", "https://github.com/jesdga95/basalt")
BASALT_MIN_COMMIT = os.environ.get("BASALT_MIN_COMMIT", "0a7208ec7")
BASALT_BUILD_MODELS_RAW = os.environ.get("BASALT_MODELS", "qwen4exp;museglimmer").strip() or "qwen4exp;museglimmer"
BASALT_BUILD_MODE = os.environ.get("BASALT_BUILD_MODE", "auto")  # auto|source|drive-only
BASALT_PREBUILT = os.environ.get("BASALT_PREBUILT", "auto").strip().lower() or "auto"  # auto|1|0
DEFAULT_PREBUILT_MANIFEST_URL = (
    "https://github.com/domoxiaojun/krupa-bot/releases/download/"
    "prebuilt-sm120/prebuilt-manifest.json"
)
DEFAULT_PREBUILT_ALLOWED_HOSTS = (
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
)
BASALT_PREBUILT_MANIFEST_URL = os.environ.get(
    "BASALT_PREBUILT_MANIFEST_URL", DEFAULT_PREBUILT_MANIFEST_URL
).strip()
BASALT_PREBUILT_ALLOWED_HOSTS = tuple(
    h.strip().lower()
    for h in os.environ.get(
        "BASALT_PREBUILT_ALLOWED_HOSTS", ",".join(DEFAULT_PREBUILT_ALLOWED_HOSTS)
    ).split(",")
    if h.strip()
) or DEFAULT_PREBUILT_ALLOWED_HOSTS
BASALT_PREBUILT_URL = os.environ.get("BASALT_PREBUILT_URL", "").strip()
BASALT_PREBUILT_SHA256 = os.environ.get("BASALT_PREBUILT_SHA256", "").strip().lower()
LLAMA_PREBUILT_URL = os.environ.get("LLAMA_PREBUILT_URL", "").strip()
LLAMA_PREBUILT_SHA256 = os.environ.get("LLAMA_PREBUILT_SHA256", "").strip().lower()
_PREBUILT_MANIFEST_LOCK = threading.Lock()
_PREBUILT_MANIFEST_CACHE: dict[str, Optional[dict[str, object]]] = {}
_BASALT_BUILD_SOURCE = "unknown"
BASALT_V071_TGZ = "basalt-v0.7.1-linux-x64.tar.gz"
BASALT_PKG_ITEMS = ("bin", "serve", "tools", "data", "pyproject.toml", "uv.lock", "requirements.txt")
CF_BIN_NAME = "cloudflared-linux-amd64"
CF_RELEASE_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/"
    "cloudflared-linux-amd64"
)


def validate_tunnel_mode(mode: str) -> str:
    norm = (mode or "cf").strip().lower()
    if norm not in ("cf", "ssh", "both"):
        raise SystemExit(
            f"[boot_g4] FATAL: invalid TUNNEL_MODE={mode!r} (expected 'cf', 'ssh' or 'both')"
        )
    return norm


def tunnel_kinds(mode: str) -> tuple[str, ...]:
    return ("cf", "ssh") if mode == "both" else (validate_tunnel_mode(mode),)


def _validate_ssh_token(val: str, pat: re.Pattern[str], label: str) -> str:
    if not val or val.startswith("-") or not pat.match(val):
        raise SystemExit(f"[boot_g4] FATAL: invalid {label}={val!r}")
    return val


def resolve_ssh_config(dry_run: bool = False) -> dict[str, object]:
    host = os.environ.get("SSH_TUNNEL_HOST", "").strip()
    user = os.environ.get("SSH_TUNNEL_USER", "").strip()
    target = os.environ.get("SSH_TUNNEL_TARGET", "").strip()
    if target and "@" in target:
        t_user, t_host = target.split("@", 1)
        if not user:
            user = t_user.strip()
        if not host:
            host = t_host.strip()

    if dry_run:
        user = user or "colab-tunnel"
        host = host or "vps.example.com"
    elif not host or not user:
        raise SystemExit(
            "[boot_g4] FATAL: TUNNEL_MODE=ssh requires SSH_TUNNEL_HOST + SSH_TUNNEL_USER "
            "(or SSH_TUNNEL_TARGET=user@host)"
        )

    host = _validate_ssh_token(host, _RE_SSH_HOST, "SSH_TUNNEL_HOST")
    user = _validate_ssh_token(user, _RE_SSH_USER, "SSH_TUNNEL_USER")
    bind_addr = os.environ.get("SSH_TUNNEL_BIND_ADDR", "").strip() or "127.0.0.1"
    if bind_addr != "*":
        bind_addr = _validate_ssh_token(bind_addr, _RE_SSH_BIND, "SSH_TUNNEL_BIND_ADDR")

    strict_host_key = (
        os.environ.get("SSH_TUNNEL_STRICT_HOST_KEY", "auto").strip().lower() or "auto"
    )
    if strict_host_key not in ("auto", "yes", "accept-new"):
        raise SystemExit(
            f"[boot_g4] FATAL: invalid SSH_TUNNEL_STRICT_HOST_KEY={strict_host_key!r} "
            "(expected 'auto', 'yes', or 'accept-new')"
        )

    return {
        "host": host,
        "user": user,
        "port": _parse_positive_int("SSH_TUNNEL_PORT", 22, max_val=65535),
        "bind_addr": bind_addr,
        "remote_port": _parse_positive_int("SSH_TUNNEL_REMOTE_PORT", PORT, max_val=65535),
        "server_alive_interval": _parse_positive_int("SSH_TUNNEL_SERVER_ALIVE_INTERVAL", 30),
        "server_alive_count_max": _parse_positive_int("SSH_TUNNEL_SERVER_ALIVE_COUNT_MAX", 3),
        "connect_timeout": _parse_positive_int("SSH_TUNNEL_CONNECT_TIMEOUT", 15),
        "retry_sleep": _parse_positive_int("SSH_TUNNEL_RETRY_SLEEP", 3),
        "strict_host_key": strict_host_key,
    }


def resolve_endpoint_url(
    tunnel_mode: str, ssh_cfg: Optional[dict[str, object]] = None
) -> str:
    if tunnel_mode == "ssh":
        explicit = os.environ.get("SSH_TUNNEL_URL", "").strip()
        if explicit:
            return explicit.rstrip("/")
        bind_addr = str((ssh_cfg or {}).get("bind_addr", "127.0.0.1")).strip() or "127.0.0.1"
        connect_host = (
            "127.0.0.1" if bind_addr in ("0.0.0.0", "::", "[::]", "*") else bind_addr
        )
        rport = int((ssh_cfg or {}).get("remote_port", PORT))
        if ":" in connect_host and not connect_host.startswith("["):
            connect_host = f"[{connect_host}]"
        return f"http://{connect_host}:{rport}"
    return PUBLIC_URL.rstrip("/")


def parse_allowed_hosts(raw: str, tunnel_mode: str = "cf") -> list[str]:
    source = (raw or "").strip()
    if not source:
        hosts = [] if tunnel_mode == "ssh" else ([PUBLIC_HOST] if PUBLIC_HOST else [])
    else:
        hosts = [h.strip() for h in source.split(",") if h.strip()]
        if not hosts and tunnel_mode != "ssh" and PUBLIC_HOST:
            hosts = [PUBLIC_HOST]
        elif tunnel_mode == "both" and PUBLIC_HOST and PUBLIC_HOST not in hosts:
            hosts.insert(0, PUBLIC_HOST)
    for req in ("127.0.0.1", "localhost"):
        if req not in hosts:
            hosts.append(req)
    return hosts


def hardware_fuse() -> str:
    fuse_marker = WORK / ".hardware_fuse_failed"
    fuse_marker.unlink(missing_ok=True)

    def _fail_fuse(msg: str) -> None:
        try:
            WORK.mkdir(parents=True, exist_ok=True)
            fuse_marker.write_text(msg + "\n", encoding="utf-8")
        except OSError:
            pass
        raise SystemExit(msg)

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        _fail_fuse(f"[boot_g4] HARDWARE FUSE: nvidia-smi failed: {exc}")

    if not out:
        _fail_fuse("[boot_g4] HARDWARE FUSE: empty nvidia-smi output")

    line = out.splitlines()[0].strip()
    parts = [p.strip() for p in line.split(",")]
    name = parts[0] if parts else ""
    cap = parts[1] if len(parts) > 1 else ""
    ok = ("6000" in name) or ("Blackwell" in name) or cap.startswith("12")
    log(f"[boot_g4] GPU: name={name!r} compute_cap={cap!r}")
    if not ok:
        _fail_fuse(
            f"[boot_g4] HARDWARE FUSE: expected G4/Blackwell/12.x, got name={name!r} cap={cap!r}"
        )
    return line


def acquire_boot_lock() -> object:
    WORK.mkdir(parents=True, exist_ok=True)
    lock_path = WORK / ".boot_g4.lock"
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        log("BOOT_ALREADY_IN_PROGRESS: another boot_g4.py holds .boot_g4.lock; exiting")
        raise SystemExit(75) from exc
    fh.seek(0)
    fh.truncate()
    fh.write(f"{os.getpid()}\n")
    fh.flush()
    return fh


def _search_glob(root: Path, pattern: str, max_depth: int) -> list[Path]:
    """BFS search for files matching fnmatch/glob pattern up to max_depth."""
    import fnmatch

    hits: list[Path] = []
    if not root.is_dir():
        return hits
    queue: list[tuple[Path, int]] = [(root, 0)]
    while queue:
        cur, depth = queue.pop(0)
        try:
            entries = list(cur.iterdir())
        except OSError:
            continue
        for ent in entries:
            if ent.is_file() and fnmatch.fnmatch(ent.name, pattern):
                hits.append(ent)
            elif ent.is_dir() and depth + 1 <= max_depth:
                queue.append((ent, depth + 1))
    return hits


def locate_drive_file(pattern: str, required: bool = True) -> Optional[Path]:
    prefer_dirs = [DRIVE_ROOT / "basalt_g4", DRIVE_ROOT / "basalt", DRIVE_ROOT]
    candidates: list[Path] = []
    for d in prefer_dirs:
        depth = 2 if d == DRIVE_ROOT else 1
        hits = _search_glob(d, pattern, max_depth=depth)
        if hits:
            candidates.extend(hits)
            break
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        chosen = candidates[0]
        log(f"[boot_g4] located {pattern} -> {chosen}")
        return chosen
    if required:
        raise SystemExit(
            f"[boot_g4] MISSING Drive file matching {pattern} "
            "(checked basalt_g4/, basalt/, MyDrive/ <=2 levels)"
        )
    return None


def _prepend_path_dir(bin_dir: Path) -> None:
    with _ENV_INSTALL_LOCK:
        if not bin_dir.is_dir():
            return
        cur = os.environ.get("PATH", "")
        parts = [p for p in cur.split(os.pathsep) if p]
        target = str(bin_dir)
        if target not in parts:
            os.environ["PATH"] = target + (os.pathsep + cur if cur else "")


def _apt_binary_name(pkg: str) -> str:
    return _APT_BIN_MAP.get(pkg, pkg)


def _apt_pkg_installed(pkg: str) -> bool:
    """Check binary packages via PATH and library-only packages via dpkg status."""
    if pkg in _APT_LIB_PACKAGES:
        try:
            proc = subprocess.run(
                ["dpkg-query", "-W", "-f=${Status}", pkg],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return proc.returncode == 0 and "install ok installed" in (proc.stdout or "")
        except Exception:
            return False
    return shutil.which(_apt_binary_name(pkg)) is not None


def _venv_has_pip(venv_py: Path) -> bool:
    if not venv_py.is_file():
        return False
    try:
        rc = subprocess.call(
            [str(venv_py), "-m", "pip", "--version"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return rc == 0
    except Exception:  # noqa: BLE001
        return False


def _create_venv(
    venv_dir: Path,
    *,
    system_site_packages: bool = False,
    with_pip: bool = True,
    preferred_python: Optional[str] = None,
    recreate: bool = False,
) -> Path:
    """Create a Python venv resiliently across Debian/Ubuntu images that omit ensurepip/python3-venv."""
    with _VENV_LOCK:
        venv_py = venv_dir / "bin" / "python"
        if not recreate and venv_py.is_file() and (not with_pip or _venv_has_pip(venv_py)):
            return venv_py
        uv_bin = shutil.which("uv")
        sys_flags = ["--system-site-packages"] if system_site_packages else []

        attempts: list[tuple[str, list[str]]] = []
        if uv_bin:
            py_sel = sys.executable if system_site_packages else (preferred_python or "")
            py_args = ["--python", py_sel] if py_sel else []
            if with_pip:
                attempts.append(("uv venv --seed", [uv_bin, "venv", *sys_flags, *py_args, "--seed", str(venv_dir)]))
            attempts.append(("uv venv", [uv_bin, "venv", *sys_flags, *py_args, str(venv_dir)]))
            if not system_site_packages and py_sel:
                attempts.append(("uv venv (default py)", [uv_bin, "venv", *(["--seed"] if with_pip else []), str(venv_dir)]))

        attempts.append(("python -m venv", [sys.executable, "-m", "venv", *sys_flags, str(venv_dir)]))
        attempts.append(("python -m venv --without-pip", [sys.executable, "-m", "venv", *sys_flags, "--without-pip", str(venv_dir)]))

        last_err = ""
        for label, cmd in attempts:
            if venv_dir.exists():
                shutil.rmtree(venv_dir, ignore_errors=True)
            try:
                _run_timed_pg(cmd, timeout_sec=90, check=True)
            except Exception as exc:  # noqa: BLE001
                last_err = f"{label}: {exc}"
                log(f"[boot_g4] WARNING: venv attempt failed ({last_err})")
                continue
            if not venv_py.is_file():
                last_err = f"{label}: missing {venv_py}"
                continue
            if with_pip and not _venv_has_pip(venv_py):
                if uv_bin:
                    try:
                        _run_timed_pg(
                            [uv_bin, "pip", "install", "--python", str(venv_py), "pip"],
                            timeout_sec=90,
                            check=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        log(f"[boot_g4] WARNING: uv pip bootstrap failed ({exc})")
                if not _venv_has_pip(venv_py):
                    last_err = f"{label}: pip unavailable in {venv_dir}"
                    continue
            log(f"[boot_g4] venv ready at {venv_dir} (via {label}, system_site_packages={system_site_packages})")
            return venv_py

        raise SystemExit(f"[boot_g4] FATAL: failed to create venv at {venv_dir} ({last_err})")


def _try_install_ninja_wheel() -> bool:
    """Fast-path ninja installation via PyPI wheel (~1-2s) to bypass slow/hung apt mirrors."""
    with _ENV_INSTALL_LOCK:
        venv_bin = Path("/opt/envs/basalt/bin")
        _prepend_path_dir(venv_bin)
        if shutil.which("ninja"):
            return True

        log("[boot_g4] installing ninja wheel (fast path, skipping apt-get)...")
        uv_bin = shutil.which("uv")
        venv_dir = Path("/opt/envs/basalt")
        venv_py = venv_dir / "bin" / "python"
        try:
            if uv_bin:
                if not venv_py.is_file():
                    _create_venv(venv_dir, system_site_packages=False, with_pip=False, preferred_python="3.12")
                if venv_py.is_file():
                    _run_timed_pg(
                        [uv_bin, "pip", "install", "--python", str(venv_py), "ninja"],
                        timeout_sec=90,
                        check=True,
                    )
                else:
                    _run_timed_pg(
                        [uv_bin, "pip", "install", "--system", "--break-system-packages", "ninja"],
                        timeout_sec=90,
                        check=True,
                    )
            else:
                rc = _run_timed_pg(
                    [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "ninja"],
                    timeout_sec=90,
                    check=False,
                )
                if rc != 0:
                    _run_timed_pg([sys.executable, "-m", "pip", "install", "-q", "ninja"], timeout_sec=90, check=True)
            _prepend_path_dir(venv_bin)
            if shutil.which("ninja"):
                log(f"[boot_g4] ninja wheel ready: {shutil.which('ninja')}")
                return True
        except Exception as exc:  # noqa: BLE001
            log(f"[boot_g4] WARNING: ninja wheel install failed ({exc}); falling back to apt-get")
        return False


def _ensure_apt_packages(packages: list[str]) -> bool:
    global _APT_UPDATED
    with _APT_LOCK:
        _prepend_path_dir(Path("/opt/envs/basalt/bin"))
        missing = [p for p in packages if not _apt_pkg_installed(p)]
        if not missing:
            return True
        if "ninja-build" in missing and _try_install_ninja_wheel():
            missing = [p for p in packages if not _apt_pkg_installed(p)]
            if not missing:
                return True
        log(f"[boot_g4] installing apt packages: {' '.join(missing)}")
        apt_env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
        apt_opts = [
            "-o", "Acquire::Retries=2",
            "-o", "Acquire::http::Timeout=20",
            "-o", "Acquire::https::Timeout=20",
            "-o", "DPkg::Lock::Timeout=30",
        ]
        try:
            if not _APT_UPDATED:
                try:
                    _run_timed_pg(
                        ["apt-get", "update", "-qq", *apt_opts],
                        timeout_sec=90,
                        env=apt_env,
                        check=True,
                    )
                    _APT_UPDATED = True
                except Exception as exc:  # noqa: BLE001
                    log(f"[boot_g4] WARNING: apt-get update failed/timed out ({exc}); attempting install with cached lists")
            _run_timed_pg(
                [
                    "apt-get", "install", "-y", "-qq", "--no-install-recommends",
                    *apt_opts,
                    "-o", "Dpkg::Options::=--force-confdef",
                    "-o", "Dpkg::Options::=--force-confold",
                    *missing,
                ],
                timeout_sec=180,
                env=apt_env,
                check=True,
            )
            return all(_apt_pkg_installed(p) for p in packages)
        except Exception as exc:  # noqa: BLE001
            _APT_UPDATED = False
            log(f"[boot_g4] WARNING: apt install failed ({exc})")
            return all(_apt_pkg_installed(p) for p in packages)


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a tar.gz archive, rejecting absolute paths, traversal, and escaping links."""
    dest_res = dest_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            norm = m.name.lstrip("./")
            if not norm or norm == ".":
                continue
            if m.name.startswith("/") or ".." in Path(m.name).parts:
                raise ValueError(f"unsafe tar member path: {m.name!r}")
            target = (dest_dir / m.name).resolve()
            if target != dest_res and dest_res not in target.parents:
                raise ValueError(f"tar member escapes destination: {m.name!r}")
            if m.issym():
                link_t = Path(m.linkname)
                if link_t.is_absolute():
                    raise ValueError(f"absolute symlink forbidden in archive: {m.name!r} -> {m.linkname!r}")
                resolved_link = (target.parent / link_t).resolve()
                if resolved_link != dest_res and dest_res not in resolved_link.parents:
                    raise ValueError(f"escaping symlink in archive: {m.name!r} -> {m.linkname!r}")
            elif m.islnk():
                if m.linkname.startswith("/") or ".." in Path(m.linkname).parts:
                    raise ValueError(f"unsafe hardlink in archive: {m.name!r} -> {m.linkname!r}")
                resolved_link = (dest_dir / m.linkname).resolve()
                if resolved_link != dest_res and dest_res not in resolved_link.parents:
                    raise ValueError(f"escaping hardlink in archive: {m.name!r} -> {m.linkname!r}")
            elif not (m.isfile() or m.isdir()):
                raise ValueError(f"unsupported special tar member: {m.name!r}")
        extract_kwargs: dict[str, object] = {"path": dest_dir, "set_attrs": True}
        if hasattr(tarfile, "fully_trusted_filter"):
            extract_kwargs["filter"] = "fully_trusted"
        for m in members:
            if m.name in (".", "./"):
                continue
            tf.extract(m, **extract_kwargs)


def _collect_cuda_lib_dirs() -> list[str]:
    """Discover existing CUDA / cuBLAS shared-library directories on the host (deduplicated)."""
    raw_dirs: list[Path] = [Path("/usr/local/cuda/lib64")]
    cuda_root = Path("/usr/local")
    if cuda_root.is_dir():
        for cand in sorted(cuda_root.glob("cuda-*/lib64"), reverse=True):
            raw_dirs.append(cand)
    for base in (Path("/usr/local/lib"), Path("/usr/lib")):
        if not base.is_dir():
            continue
        for pat in (
            "python*/dist-packages/nvidia/cublas/lib",
            "python*/dist-packages/nvidia/cuda_runtime/lib",
            "python*/site-packages/nvidia/cublas/lib",
            "python*/site-packages/nvidia/cuda_runtime/lib",
        ):
            for cand in sorted(base.glob(pat)):
                raw_dirs.append(cand)
    out: list[str] = []
    seen: set[str] = set()
    for d in raw_dirs:
        if not d.is_dir():
            continue
        s = str(d)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _env_with_cuda_libs(extra_front: Optional[list[str]] = None) -> dict[str, str]:
    env = dict(os.environ)
    parts: list[str] = []
    for p in (extra_front or []):
        if p and p not in parts:
            parts.append(p)
    cur = env.get("LD_LIBRARY_PATH", "")
    for p in cur.split(os.pathsep):
        if p and p not in parts:
            parts.append(p)
    for p in _collect_cuda_lib_dirs():
        if p not in parts:
            parts.append(p)
    if parts:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(parts)
    return env


def _probe_nvidia_driver_major() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except Exception:  # noqa: BLE001
        return None
    if not out:
        return None
    first = out.splitlines()[0].strip().split(".")[0]
    return int(first) if first.isdigit() else None


def _cuda_major_from_version(ver: str) -> Optional[int]:
    m = re.match(r"^\s*(\d+)", str(ver or ""))
    return int(m.group(1)) if m else None


def _can_load_cublas_major(cuda_major: int) -> bool:
    """Verify libcublasLt.so.<major> and libcublas.so.<major> are loadable on Linux."""
    if sys.platform != "linux" or cuda_major <= 0:
        return True
    import ctypes

    names = (f"libcublasLt.so.{cuda_major}", f"libcublas.so.{cuda_major}")
    search_dirs = [None, *_collect_cuda_lib_dirs()]
    for lib_name in names:
        loaded = False
        for d in search_dirs:
            cand = lib_name if d is None else str(Path(d) / lib_name)
            try:
                ctypes.CDLL(cand)
                loaded = True
                break
            except OSError:
                continue
        if not loaded:
            return False
    return True


def _host_allowed(url: str, allowed_hosts: tuple[str, ...], *, allow_file_url: bool = False) -> bool:
    parsed = urllib.parse.urlsplit(url)
    if allow_file_url and parsed.scheme == "file":
        return True
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    return host in allowed_hosts


def _fetch_prebuilt_manifest(
    manifest_url: str,
    *,
    allowed_hosts: tuple[str, ...] = BASALT_PREBUILT_ALLOWED_HOSTS,
    allow_file_url: bool = False,
) -> Optional[dict[str, object]]:
    """Singleflight-cached fetch of prebuilt-manifest.json (fail-open returning None)."""
    norm_url = (manifest_url or "").strip()
    if not norm_url or norm_url.lower() in ("none", "0", "off", "false"):
        return None
    with _PREBUILT_MANIFEST_LOCK:
        if norm_url in _PREBUILT_MANIFEST_CACHE:
            return _PREBUILT_MANIFEST_CACHE[norm_url]
        if not _host_allowed(norm_url, allowed_hosts, allow_file_url=allow_file_url):
            log(f"[boot_g4] WARNING: refusing untrusted prebuilt manifest URL: {norm_url!r}")
            _PREBUILT_MANIFEST_CACHE[norm_url] = None
            return None
        try:
            req = urllib.request.Request(norm_url, headers={"User-Agent": "colab-g4-basalt/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310
                final_url = resp.geturl() or norm_url
                if not _host_allowed(final_url, allowed_hosts, allow_file_url=allow_file_url):
                    raise ValueError(f"manifest redirected to untrusted URL: {final_url!r}")
                raw = resp.read(256 * 1024)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("manifest root must be a JSON object")
            if data.get("schema_version") != 1:
                raise ValueError(f"unsupported manifest schema_version={data.get('schema_version')!r}")
            if str(data.get("arch", "")).strip().lower() != "sm_120":
                raise ValueError(f"unsupported manifest arch={data.get('arch')!r}")
            if str(data.get("os", "linux-x64")).strip().lower() != "linux-x64":
                raise ValueError(f"unsupported manifest os={data.get('os')!r}")
            _PREBUILT_MANIFEST_CACHE[norm_url] = data
            return data
        except Exception as exc:  # noqa: BLE001
            log(f"[boot_g4] WARNING: prebuilt manifest unavailable ({exc}); will fall back to source build if needed")
            _PREBUILT_MANIFEST_CACHE[norm_url] = None
            return None


def _parse_basalt_models_set(raw: str) -> set[str]:
    return {t.strip().lower() for t in re.split(r"[;,\s]+", raw or "") if t.strip()}


def _basalt_models_cmake_arg(raw: str = BASALT_BUILD_MODELS_RAW) -> str:
    tokens = _parse_basalt_models_set(raw)
    if not tokens or "all" in tokens:
        return "all"
    ordered = (["qwen4exp"] if "qwen4exp" in tokens else []) + sorted(t for t in tokens if t != "qwen4exp")
    return ";".join(ordered)


def _basalt_models_label(raw: str = BASALT_BUILD_MODELS_RAW) -> str:
    return _basalt_models_cmake_arg(raw).replace(";", ",")


def _basalt_models_cover(available_raw: str, required_raw: str) -> bool:
    """Return True when compiled Basalt `available_raw` models cover every architecture in `required_raw`."""
    avail = _parse_basalt_models_set(available_raw)
    req = _parse_basalt_models_set(required_raw)
    if not req:
        return True
    if "all" in avail:
        return True
    return req.issubset(avail)


def _resolve_prebuilt_from_manifest(
    component: str,
    *,
    manifest_url: str = BASALT_PREBUILT_MANIFEST_URL,
    allowed_hosts: tuple[str, ...] = BASALT_PREBUILT_ALLOWED_HOSTS,
    mode: str = BASALT_PREBUILT,
    allow_file_url: bool = False,
    driver_major_override: Optional[int] = None,
    check_cublas: bool = True,
    required_models: Optional[str] = None,
) -> Optional[dict[str, object]]:
    """Resolve (url, sha256, commit, cuda_version, min_driver, models) for `basalt` or `llama` from manifest."""
    norm_mode = (mode or "auto").strip().lower()
    if norm_mode == "0":
        return None
    if norm_mode not in ("auto", "1"):
        return None
    manifest = _fetch_prebuilt_manifest(
        manifest_url, allowed_hosts=allowed_hosts, allow_file_url=allow_file_url
    )
    if not manifest:
        return None
    entry = manifest.get(component)
    if not isinstance(entry, dict):
        return None
    url = str(entry.get("url") or "").strip()
    sha = str(entry.get("sha256") or "").strip().lower()
    if not url or not _RE_SHA256.fullmatch(sha):
        log(f"[boot_g4] WARNING: manifest entry for {component} has invalid url/sha256")
        return None
    if not _host_allowed(url, allowed_hosts, allow_file_url=allow_file_url):
        log(f"[boot_g4] WARNING: manifest asset URL for {component} outside allowed hosts: {url!r}")
        return None
    entry_models = str(entry.get("models") or "").strip()
    if component == "basalt":
        req_models = required_models if required_models is not None else _basalt_models_label()
        if req_models and not _basalt_models_cover(entry_models, req_models):
            log(
                f"[boot_g4] WARNING: prebuilt basalt models={entry_models!r} does not cover required "
                f"{req_models!r}; falling back to source build"
            )
            return None
    min_drv = int(entry.get("min_driver") or manifest.get("min_driver") or 0)
    host_drv = driver_major_override if driver_major_override is not None else _probe_nvidia_driver_major()
    if min_drv > 0 and host_drv is not None and host_drv < min_drv:
        log(
            f"[boot_g4] WARNING: prebuilt {component} requires NVIDIA driver >= {min_drv}, "
            f"host has {host_drv}; falling back to source build"
        )
        return None
    cuda_ver = str(entry.get("cuda_version") or manifest.get("cuda_version") or "").strip()
    cuda_major = _cuda_major_from_version(cuda_ver)
    if check_cublas and cuda_major and not _can_load_cublas_major(cuda_major):
        log(
            f"[boot_g4] WARNING: prebuilt {component} needs CUDA {cuda_major} cuBLAS "
            f"(libcublas.so.{cuda_major}), not loadable on host; falling back to source build"
        )
        return None
    return {
        "url": url,
        "sha256": sha,
        "commit": str(entry.get("commit") or "").strip(),
        "models": entry_models,
        "cuda_version": cuda_ver,
        "min_driver": min_drv,
    }


def _try_fetch_prebuilt_archive(
    label: str,
    url: str,
    expected_sha256: str,
    dest_dir: Path,
    validate_fn: Callable[[Path], Optional[Path]],
    *,
    commit_marker_name: str,
    commit_label: str = "",
    mode: str = BASALT_PREBUILT,
    allow_file_url: bool = False,
) -> Optional[Path]:
    """Download, SHA256-verify, safely extract, and validate an optional prebuilt sm_120 tar.gz archive.

    Returns the validated executable path on success, or None (logging a clear warning) to fall back cleanly.
    """
    norm_mode = (mode or "auto").strip().lower()
    if norm_mode == "0" or not url:
        return None
    if norm_mode not in ("auto", "1"):
        log(f"[boot_g4] WARNING: ignoring unknown BASALT_PREBUILT={mode!r} for {label}")
        return None
    allowed_scheme = url.startswith("https://") or (allow_file_url and url.startswith("file://"))
    if not allowed_scheme:
        log(f"[boot_g4] WARNING: refusing non-HTTPS prebuilt URL for {label}: {url!r}; falling back to source build")
        return None
    sha_want = (expected_sha256 or "").strip().lower()
    if not _RE_SHA256.fullmatch(sha_want):
        log(f"[boot_g4] WARNING: prebuilt {label} requires a valid 64-hex SHA256; falling back to source build")
        return None

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive: Optional[Path] = None
    stage_dir: Optional[Path] = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".prebuilt_{label}_", suffix=".tar.gz", dir=str(dest_dir.parent))
        os.close(fd)
        tmp_archive = Path(tmp_name)
        log(f"[boot_g4] fetching prebuilt {label} from {url} (sha256={sha_want[:12]}...)")
        t0 = time.monotonic()
        req = urllib.request.Request(url, headers={"User-Agent": "colab-g4-basalt/1.0"})
        hasher = hashlib.sha256()
        total_bytes = 0
        with urllib.request.urlopen(req, timeout=90) as resp, open(tmp_archive, "wb") as fh:  # noqa: S310
            final_url = resp.geturl() or url
            if not (final_url.startswith("https://") or (allow_file_url and final_url.startswith("file://"))):
                raise ValueError(f"refusing redirect to non-HTTPS URL: {final_url!r}")
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                hasher.update(chunk)
                fh.write(chunk)
                total_bytes += len(chunk)
        got_sha = hasher.hexdigest()
        if got_sha != sha_want:
            raise ValueError(f"SHA256 mismatch: expected {sha_want}, got {got_sha}")

        stage_dir = Path(tempfile.mkdtemp(prefix=f".prebuilt_stage_{label}_", dir=str(dest_dir.parent)))
        _safe_extract_tar_gz(tmp_archive, stage_dir)
        exe_in_stage = validate_fn(stage_dir)
        if exe_in_stage is None:
            raise ValueError(f"prebuilt {label} failed binary/package verification")

        rel_exe = exe_in_stage.resolve().relative_to(stage_dir.resolve())
        clean_tag = re.sub(r"[^A-Za-z0-9._+-]+", "-", (commit_label or "").strip()).strip("-.")[:20]
        marker_val = f"prebuilt-{clean_tag}" if clean_tag else f"prebuilt-{sha_want[:12]}"
        (stage_dir / commit_marker_name).write_text(f"{marker_val}\n", encoding="utf-8")
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        os.replace(stage_dir, dest_dir)
        stage_dir = None
        final_exe = dest_dir / rel_exe
        log(
            f"[boot_g4] prebuilt {label} verified & staged in {time.monotonic() - t0:.1f}s "
            f"({total_bytes / (1024 * 1024):.1f} MiB, {marker_val}) -> {final_exe}"
        )
        return final_exe
    except Exception as exc:  # noqa: BLE001
        log(f"[boot_g4] WARNING: prebuilt {label} unavailable/rejected ({exc}); falling back cleanly")
        return None
    finally:
        if tmp_archive is not None:
            tmp_archive.unlink(missing_ok=True)
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def _find_basalt_bin_in_pkg(pkg_dir: Path) -> Optional[Path]:
    direct = pkg_dir / "bin" / "basalt"
    if direct.is_file():
        return direct
    for cand in pkg_dir.rglob("basalt"):
        if cand.is_file() and cand.parent.name == "bin":
            return cand
    for cand in pkg_dir.rglob("basalt"):
        if cand.is_file():
            return cand
    return None


def _chmod_basalt_bins(basalt_bin: Path) -> None:
    """Ensure bin/basalt and sibling bin/basalt-vision sidecar (if present) are executable."""
    basalt_bin.chmod(0o755)
    vision_bin = basalt_bin.parent / "basalt-vision"
    if vision_bin.is_file():
        vision_bin.chmod(0o755)


def _basalt_pkg_complete(pkg_root: Path) -> bool:
    """Verify staged Basalt package contains serve/, tools/ (model_file.py + tokenizer.py), and uv.lock when doctor.py exists."""
    if not (pkg_root / "serve").is_dir():
        return False
    tools_dir = pkg_root / "tools"
    if not tools_dir.is_dir():
        return False
    has_mf = (tools_dir / "model_file.py").is_file() or any(tools_dir.rglob("model_file.py"))
    has_tok = (tools_dir / "tokenizer.py").is_file() or any(tools_dir.rglob("tokenizer.py"))
    if not (has_mf and has_tok):
        return False
    # Basalt main >= e9273b75d runs `python -m serve.doctor` on `basalt serve`, which requires uv.lock + pyproject.toml.
    if (pkg_root / "serve" / "doctor.py").is_file():
        if not ((pkg_root / "uv.lock").is_file() and (pkg_root / "pyproject.toml").is_file()):
            return False
    return True


def _backfill_basalt_pkg_metadata(pkg_root: Path, src_dir: Path) -> None:
    """Backfill missing tools/ or pyproject.toml/uv.lock from basalt-src so already-compiled binaries need no rebuild."""
    src_tools = src_dir / "tools"
    if src_tools.is_dir() and not (pkg_root / "tools").exists():
        log(f"[boot_g4] backfilling missing tools/ from {src_tools} -> {pkg_root / 'tools'}")
        shutil.copytree(src_tools, pkg_root / "tools")
    for fname in ("pyproject.toml", "uv.lock", "requirements.txt"):
        src_f = src_dir / fname
        dst_f = pkg_root / fname
        if src_f.is_file() and not dst_f.is_file():
            log(f"[boot_g4] backfilling missing {fname} from {src_f} -> {dst_f}")
            shutil.copy2(src_f, dst_f)


def _atomic_write_targz_to_drive(src_dir: Path, archive_name: str) -> None:
    if not DRIVE_ROOT.is_dir():
        return
    dst_dir = DRIVE_ROOT / "basalt_g4"
    dst_dir.mkdir(parents=True, exist_ok=True)
    local_tmp = WORK / f".{archive_name}.tmp"
    subprocess.check_call(["tar", "-czf", str(local_tmp), "-C", str(src_dir), "."], timeout=300)
    drive_tmp = dst_dir / f".{archive_name}.tmp"
    drive_final = dst_dir / archive_name
    log(f"[boot_g4] caching built Basalt archive atomically to {drive_final}")
    with open(local_tmp, "rb") as fi, open(drive_tmp, "wb") as fo:
        shutil.copyfileobj(fi, fo, length=8 * 1024 * 1024)
        fo.flush()
        os.fsync(fo.fileno())
    os.replace(drive_tmp, drive_final)
    subprocess.run(["sync"], check=False, timeout=60)
    local_tmp.unlink(missing_ok=True)


def _clear_mismatched_cmake_cache(build_dir: Path, generator: str) -> None:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return
    try:
        text = cache.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return
    m = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.+)$", text, flags=re.MULTILINE)
    if m and m.group(1).strip() != generator:
        log(f"[boot_g4] clearing stale CMake cache ({m.group(1).strip()} -> {generator}) in {build_dir}")
        cache.unlink(missing_ok=True)
        shutil.rmtree(build_dir / "CMakeFiles", ignore_errors=True)


def _build_basalt_from_source(pkg_dir: Path) -> Path:
    if not _ensure_apt_packages(["git", "cmake"]):
        raise SystemExit("[boot_g4] git/cmake required to compile basalt main")
    use_ninja = _ensure_apt_packages(["ninja-build"]) and shutil.which("ninja") is not None

    src_dir = WORK / "basalt-src"
    if (src_dir / ".git").is_dir():
        log(f"[boot_g4] updating existing source at {src_dir}")
        subprocess.check_call(["git", "-C", str(src_dir), "fetch", "origin", "main"], timeout=180)
        subprocess.check_call(["git", "-C", str(src_dir), "checkout", "main"], timeout=60)
        subprocess.check_call(["git", "-C", str(src_dir), "reset", "--hard", "origin/main"], timeout=60)
    else:
        if src_dir.exists():
            shutil.rmtree(src_dir)
        log(f"[boot_g4] cloning {BASALT_REPO} -> {src_dir}")
        subprocess.check_call(
            ["git", "clone", "--filter=blob:none", BASALT_REPO, str(src_dir)],
            timeout=180,
        )

    # Verify commit >= BASALT_MIN_COMMIT (0a7208ec7: v0.11.0+ main incl. museglimmer, PR #4057 kernel fusion & single-slot wide spec)
    rc = subprocess.call(
        ["git", "-C", str(src_dir), "merge-base", "--is-ancestor", BASALT_MIN_COMMIT, "HEAD"],
        timeout=30,
    )
    if rc != 0:
        raise SystemExit(
            f"[boot_g4] Basalt HEAD is older than required fix commit {BASALT_MIN_COMMIT}"
        )

    sha = subprocess.check_output(
        ["git", "-C", str(src_dir), "rev-parse", "--short", "HEAD"], text=True, timeout=30
    ).strip()
    gen_name = "Ninja" if use_ninja else "Unix Makefiles"
    _clear_mismatched_cmake_cache(src_dir / "build", gen_name)
    models_cmake = _basalt_models_cmake_arg()
    models_label = _basalt_models_label()
    log(f"[boot_g4] building Basalt main@{sha} ({models_label}, sm_120, gen={'Ninja' if use_ninja else 'Makefiles'})...")
    t0 = time.time()
    cmake_cfg = [
        "cmake", "-S", str(src_dir), "-B", str(src_dir / "build"),
        "-G", gen_name,
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DBASALT_MODELS={models_cmake}",
        "-DCMAKE_CUDA_ARCHITECTURES=120",
    ]
    _run_timed_pg(cmake_cfg, timeout_sec=300, check=True)
    build_cmd = ["cmake", "--build", str(src_dir / "build")]
    if not use_ninja:
        build_cmd.append("--parallel")
    _run_timed_pg(build_cmd, timeout_sec=900, check=True)
    log(f"[boot_g4] Basalt build finished in {time.time() - t0:.1f}s")

    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for item in BASALT_PKG_ITEMS:
        s = src_dir / item
        d = pkg_dir / item
        if s.is_dir():
            shutil.copytree(s, d)
        elif s.is_file():
            shutil.copy2(s, d)
    (pkg_dir / ".basalt_commit").write_text(f"{sha}\n", encoding="utf-8")
    (pkg_dir / ".basalt_models").write_text(f"{models_label}\n", encoding="utf-8")

    built_bin = _find_basalt_bin_in_pkg(pkg_dir)
    if not built_bin:
        raise SystemExit("[boot_g4] built bin/basalt missing after cmake --build")
    if (src_dir / "tools").is_dir() and not _basalt_pkg_complete(pkg_dir):
        raise SystemExit(
            "[boot_g4] FATAL: staged Basalt package missing serve/ or tools/model_file.py"
        )
    _chmod_basalt_bins(built_bin)

    try:
        _atomic_write_targz_to_drive(pkg_dir, f"basalt-main-{sha}-sm120.tar.gz")
    except Exception as exc:  # noqa: BLE001
        log(f"[boot_g4] WARNING: Drive cache write-back failed (non-fatal): {exc}")
    return built_bin


def _basalt_help_supports_kv_pool_floor(help_txt: str) -> bool:
    """Return True when Basalt --help advertises `--kv-pool on|full|N` (pre-held KvReservoir floor)."""
    if "--kv-pool" not in help_txt:
        return False
    return any(tok in help_txt for tok in ("on|full|N", "full|N", "count of tokens"))


def _basalt_bin_supports_kv_pool_floor(basalt_bin: Path) -> bool:
    """Probe the compiled C++ basalt binary directly for `--kv-pool on|full|N` support."""
    try:
        out = subprocess.check_output(
            [str(basalt_bin), "--help"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=15,
        )
    except Exception:  # noqa: BLE001
        return False
    return _basalt_help_supports_kv_pool_floor(out)


def _basalt_pkg_models_ok(pkg_root: Path, required_arch: str = MODEL_ARCH) -> bool:
    """Return True only when staged/cached Basalt package has `.basalt_models` covering `required_arch`."""
    marker = pkg_root / ".basalt_models"
    if not marker.is_file():
        return False
    avail = marker.read_text(encoding="utf-8", errors="ignore").strip()
    return _basalt_models_cover(avail, required_arch)


def _check_staged_basalt_against_prebuilt(
    pkg_root: Path,
    commit_val: str,
    *,
    prebuilt_mode: str = BASALT_PREBUILT,
    build_mode: str = BASALT_BUILD_MODE,
    prebuilt_url: str = BASALT_PREBUILT_URL,
    prebuilt_sha256: str = BASALT_PREBUILT_SHA256,
    resolved_manifest: Optional[dict[str, object]] = None,
    manifest_resolver: Optional[Callable[[], Optional[dict[str, object]]]] = None,
) -> tuple[bool, str]:
    """Verify staged Basalt against active prebuilt target commit/models (fail-open if manifest unreachable)."""
    if (prebuilt_mode or "auto").strip().lower() == "0" or build_mode in ("source", "drive-only"):
        return True, ""
    marker = pkg_root / ".basalt_models"
    staged_models = (
        marker.read_text(encoding="utf-8", errors="ignore").strip()
        if marker.is_file()
        else ""
    )
    target_commit = ""
    target_sha = ""
    target_models = ""
    if prebuilt_url or _RE_SHA256.fullmatch((prebuilt_sha256 or "").strip().lower()):
        target_sha = (prebuilt_sha256 or "").strip().lower()
        if not _RE_SHA256.fullmatch(target_sha):
            return True, ""
    else:
        res = resolved_manifest
        if res is None and manifest_resolver is not None:
            res = manifest_resolver()
        if not res:
            # Manifest unreachable -> fail-open to keep offline hot restart working.
            return True, ""
        target_commit = str(res.get("commit") or "").strip()
        target_sha = str(res.get("sha256") or "").strip().lower()
        target_models = str(res.get("models") or "").strip()

    clean_tag = re.sub(r"[^A-Za-z0-9._+-]+", "-", target_commit).strip("-.")[:20]
    expected_marker = (
        f"prebuilt-{clean_tag}"
        if clean_tag
        else (f"prebuilt-{target_sha[:12]}" if target_sha else "")
    )
    if commit_val.startswith("prebuilt-") and expected_marker and commit_val != expected_marker:
        return False, f"staged {commit_val!r} != target prebuilt {expected_marker!r}"
    if target_models and not _basalt_models_cover(staged_models, target_models):
        return (
            False,
            f"staged models {staged_models!r} do not cover target prebuilt models {target_models!r}",
        )
    return True, ""


def ensure_basalt_binary(rebuild: bool = False) -> tuple[Path, Path]:
    """Return (basalt_bin, pkg_root). Prefers main >= 0a7208ec7 (v0.11.0+ qwen4exp;museglimmer)."""
    global _BASALT_BUILD_SOURCE
    pkg = WORK / "basalt_pkg"
    commit_marker = pkg / ".basalt_commit"
    resolved_manifest: Optional[dict[str, object]] = None
    manifest_checked = False

    def _get_manifest_once() -> Optional[dict[str, object]]:
        nonlocal resolved_manifest, manifest_checked
        if not manifest_checked:
            manifest_checked = True
            resolved_manifest = _resolve_prebuilt_from_manifest("basalt")
        return resolved_manifest

    if (not rebuild) and commit_marker.is_file():
        existing = _find_basalt_bin_in_pkg(pkg)
        commit_val = commit_marker.read_text(encoding="utf-8").strip()
        commit_ok = bool(commit_val)
        src_dir = WORK / "basalt-src"
        if commit_ok and (src_dir / ".git").is_dir() and commit_val != "drive-cached" and not commit_val.startswith("prebuilt-"):
            rc = subprocess.call(
                ["git", "-C", str(src_dir), "merge-base", "--is-ancestor", BASALT_MIN_COMMIT, commit_val]
            )
            if rc != 0:
                log(f"[boot_g4] staged Basalt {commit_val} is older than {BASALT_MIN_COMMIT}; rebuilding")
                commit_ok = False
        if existing and commit_ok and BASALT_BUILD_MODE != "drive-only":
            _chmod_basalt_bins(existing)
            if not _basalt_bin_supports_kv_pool_floor(existing):
                log(
                    f"[boot_g4] staged Basalt binary ({commit_val}) lacks `--kv-pool on|full|N` support "
                    f"(requires >= {BASALT_MIN_COMMIT}); rebuilding from source"
                )
                commit_ok = False
            elif not _basalt_pkg_models_ok(existing.parent.parent, MODEL_ARCH):
                log(
                    f"[boot_g4] staged Basalt binary ({commit_val}) missing `.basalt_models` or lacks arch {MODEL_ARCH!r}; refreshing"
                )
                commit_ok = False
            else:
                pb_ok, pb_reason = _check_staged_basalt_against_prebuilt(
                    existing.parent.parent,
                    commit_val,
                    manifest_resolver=_get_manifest_once,
                )
                if not pb_ok:
                    log(f"[boot_g4] staged Basalt binary outdated ({pb_reason}); refreshing prebuilt")
                    commit_ok = False
        if existing and commit_ok:
            pkg_root = existing.parent.parent
            if not _basalt_pkg_complete(pkg_root):
                _backfill_basalt_pkg_metadata(pkg_root, src_dir)
            if _basalt_pkg_complete(pkg_root):
                _chmod_basalt_bins(existing)
                _BASALT_BUILD_SOURCE = "prebuilt" if commit_val.startswith("prebuilt-") else "staged"
                log(f"[boot_g4] reusing staged Basalt main ({commit_val}): {existing}")
                return existing, pkg_root
            log(
                f"[boot_g4] staged Basalt at {pkg_root} is incomplete "
                "(missing tools/ or uv.lock/pyproject.toml); discarding stale package"
            )

    if not rebuild and BASALT_BUILD_MODE not in ("drive-only", "source"):
        pb_url = BASALT_PREBUILT_URL
        pb_sha = BASALT_PREBUILT_SHA256
        pb_commit = ""
        if not pb_url:
            resolved = _get_manifest_once()
            if resolved:
                pb_url = str(resolved["url"])
                pb_sha = str(resolved["sha256"])
                pb_commit = str(resolved.get("commit") or "")

        def _validate_basalt_prebuilt(stage_dir: Path) -> Optional[Path]:
            b = _find_basalt_bin_in_pkg(stage_dir)
            if not b:
                return None
            pkg_root = b.parent.parent
            if not _basalt_pkg_complete(pkg_root):
                return None
            _chmod_basalt_bins(b)
            if not _basalt_bin_supports_kv_pool_floor(b):
                return None
            if not _basalt_pkg_models_ok(pkg_root, MODEL_ARCH):
                log(f"[boot_g4] WARNING: prebuilt basalt archive lacks required arch {MODEL_ARCH!r}; skipping")
                return None
            return b

        pb = _try_fetch_prebuilt_archive(
            "basalt",
            pb_url,
            pb_sha,
            pkg,
            _validate_basalt_prebuilt,
            commit_marker_name=".basalt_commit",
            commit_label=pb_commit,
        )
        if pb is not None:
            _BASALT_BUILD_SOURCE = "prebuilt"
            return pb, pb.parent.parent

    if not rebuild:
        drive_main = locate_drive_file("basalt-main-*-sm120.tar.gz", required=False)
        if drive_main:
            if pkg.exists():
                shutil.rmtree(pkg)
            pkg.mkdir(parents=True, exist_ok=True)
            log(f"[boot_g4] extracting cached Basalt main {drive_main} -> {pkg}")
            subprocess.check_call(["tar", "-xzf", str(drive_main), "-C", str(pkg)], timeout=180)
            b = _find_basalt_bin_in_pkg(pkg)
            if b:
                pkg_root = b.parent.parent
                if _basalt_pkg_complete(pkg_root):
                    _chmod_basalt_bins(b)
                    cached_commit = commit_marker.read_text(encoding="utf-8").strip() if commit_marker.is_file() else ""
                    if cached_commit and (WORK / "basalt-src" / ".git").is_dir():
                        rc = subprocess.call(
                            ["git", "-C", str(WORK / "basalt-src"), "merge-base", "--is-ancestor", BASALT_MIN_COMMIT, cached_commit]
                        )
                        if rc != 0:
                            log(f"[boot_g4] Drive archive commit {cached_commit} < {BASALT_MIN_COMMIT}; rebuilding")
                            b = None
                    if b is not None and BASALT_BUILD_MODE != "drive-only" and not _basalt_bin_supports_kv_pool_floor(b):
                        log(
                            f"[boot_g4] Drive archive binary ({cached_commit or 'unknown'}) lacks "
                            f"`--kv-pool on|full|N` (requires >= {BASALT_MIN_COMMIT}); rebuilding"
                        )
                        b = None
                    if b is not None and BASALT_BUILD_MODE != "drive-only" and not _basalt_pkg_models_ok(pkg_root, MODEL_ARCH):
                        log(
                            f"[boot_g4] Drive archive binary ({cached_commit or 'unknown'}) lacks "
                            f"model arch {MODEL_ARCH!r}; rebuilding"
                        )
                        b = None
                    if b is not None:
                        if not commit_marker.is_file():
                            commit_marker.write_text("drive-cached\n", encoding="utf-8")
                        _BASALT_BUILD_SOURCE = "drive"
                        return b, pkg_root
                else:
                    log(
                        f"[boot_g4] cached archive {drive_main} is missing tools/model_file.py; "
                        "rebuilding from source to refresh cache"
                    )

    if BASALT_BUILD_MODE != "drive-only":
        b = _build_basalt_from_source(pkg)
        _BASALT_BUILD_SOURCE = "source"
        return b, b.parent.parent

    if os.environ.get("BASALT_ALLOW_V071_FALLBACK", "0") == "1":
        v071 = locate_drive_file(BASALT_V071_TGZ, required=True)
        assert v071 is not None
        log("[boot_g4] WARNING: falling back to v0.7.1 (known C=8 verify-window deadlock risk!)")
        if pkg.exists():
            shutil.rmtree(pkg)
        pkg.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["tar", "-xzf", str(v071), "-C", str(pkg)], timeout=180)
        b = _find_basalt_bin_in_pkg(pkg)
        if not b:
            raise SystemExit("[boot_g4] bin/basalt missing in v0.7.1 archive")
        _chmod_basalt_bins(b)
        return b, b.parent.parent

    raise SystemExit(
        "[boot_g4] No Basalt main archive on Drive and BASALT_BUILD_MODE=drive-only "
        "(refusing unsafe v0.7.1 unless BASALT_ALLOW_V071_FALLBACK=1)"
    )


def ensure_llama_server_binary(rebuild: bool = False) -> tuple[Path, Path]:
    """Return (llama_server_bin, llama_pkg_bin_dir). Builds sm_120 CUDA binary if absent."""
    llama_pkg = WORK / "llama_pkg"
    llama_bin_dir = llama_pkg / "bin"
    llama_bin = llama_bin_dir / "llama-server"
    commit_marker = llama_pkg / ".llama_commit"

    if (not rebuild) and commit_marker.is_file() and llama_bin.is_file():
        llama_bin.chmod(0o755)
        commit_val = commit_marker.read_text(encoding="utf-8").strip() or "cached"
        log(f"[boot_g4] reusing staged llama-server ({commit_val}): {llama_bin}")
        return llama_bin, llama_bin_dir

    if not rebuild and BASALT_BUILD_MODE != "source":
        pl_url = LLAMA_PREBUILT_URL
        pl_sha = LLAMA_PREBUILT_SHA256
        pl_commit = ""
        if not pl_url:
            resolved = _resolve_prebuilt_from_manifest("llama")
            if resolved:
                pl_url = str(resolved["url"])
                pl_sha = str(resolved["sha256"])
                pl_commit = str(resolved.get("commit") or "")

        def _validate_llama_prebuilt(stage_dir: Path) -> Optional[Path]:
            cand = stage_dir / "bin" / "llama-server"
            if not cand.is_file():
                return None
            cand.chmod(0o755)
            try:
                rc = subprocess.call(
                    [str(cand), "--version"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15,
                    env=_env_with_cuda_libs([str(cand.parent)]),
                )
                if rc != 0:
                    return None
            except Exception:  # noqa: BLE001
                return None
            return cand

        pl = _try_fetch_prebuilt_archive(
            "llama-server",
            pl_url,
            pl_sha,
            llama_pkg,
            _validate_llama_prebuilt,
            commit_marker_name=".llama_commit",
            commit_label=pl_commit,
        )
        if pl is not None:
            return pl, llama_bin_dir

    if not rebuild:
        drive_tgz = locate_drive_file("llama-server-main-*-sm120.tar.gz", required=False)
        if drive_tgz:
            if llama_pkg.exists():
                shutil.rmtree(llama_pkg)
            llama_pkg.mkdir(parents=True, exist_ok=True)
            log(f"[boot_g4] extracting cached llama-server {drive_tgz} -> {llama_pkg}")
            subprocess.check_call(["tar", "-xzf", str(drive_tgz), "-C", str(llama_pkg)], timeout=180)
            if llama_bin.is_file():
                llama_bin.chmod(0o755)
                if not commit_marker.is_file():
                    commit_marker.write_text("drive-cached\n", encoding="utf-8")
                return llama_bin, llama_bin_dir

    if not _ensure_apt_packages(["git", "cmake"]):
        raise SystemExit("[boot_g4] git/cmake required to compile llama-server")
    use_ninja = _ensure_apt_packages(["ninja-build"]) and shutil.which("ninja") is not None

    src_dir = WORK / "llama.cpp-src"
    if (src_dir / ".git").is_dir():
        log(f"[boot_g4] updating llama.cpp source at {src_dir}")
        subprocess.check_call(["git", "-C", str(src_dir), "fetch", "--depth", "1", "origin"], timeout=180)
        subprocess.check_call(["git", "-C", str(src_dir), "reset", "--hard", "FETCH_HEAD"], timeout=60)
    else:
        if src_dir.exists():
            shutil.rmtree(src_dir)
        log(f"[boot_g4] shallow-cloning {LLAMA_CPP_REPO} -> {src_dir}")
        subprocess.check_call(["git", "clone", "--depth", "1", LLAMA_CPP_REPO, str(src_dir)], timeout=180)

    sha = subprocess.check_output(
        ["git", "-C", str(src_dir), "rev-parse", "--short", "HEAD"], text=True, timeout=30
    ).strip()
    gen_name = "Ninja" if use_ninja else "Unix Makefiles"
    _clear_mismatched_cmake_cache(src_dir / "build", gen_name)
    log(f"[boot_g4] building llama-server@{sha} (CUDA sm_120, gen={'Ninja' if use_ninja else 'Makefiles'})...")
    t0 = time.time()
    _run_timed_pg(
        [
            "cmake", "-S", str(src_dir), "-B", str(src_dir / "build"),
            "-G", gen_name,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=120",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_TOOLS=ON",
            "-DLLAMA_CURL=OFF",
        ],
        timeout_sec=300,
        check=True,
    )
    llama_build_cmd = ["cmake", "--build", str(src_dir / "build"), "--target", "llama-server"]
    if not use_ninja:
        llama_build_cmd.append("--parallel")
    _run_timed_pg(llama_build_cmd, timeout_sec=900, check=True)
    log(f"[boot_g4] llama-server build finished in {time.time() - t0:.1f}s")

    src_bin_dir = src_dir / "build" / "bin"
    if not (src_bin_dir / "llama-server").is_file():
        raise SystemExit("[boot_g4] built build/bin/llama-server missing after cmake --build")

    if llama_pkg.exists():
        shutil.rmtree(llama_pkg)
    llama_pkg.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_bin_dir, llama_bin_dir, symlinks=True)
    llama_bin.chmod(0o755)
    commit_marker.write_text(f"{sha}\n", encoding="utf-8")

    try:
        _atomic_write_targz_to_drive(llama_pkg, f"llama-server-main-{sha}-sm120.tar.gz")
    except Exception as exc:  # noqa: BLE001
        log(f"[boot_g4] WARNING: Drive cache write-back for llama-server failed (non-fatal): {exc}")
    return llama_bin, llama_bin_dir


def _find_uv_binary() -> Optional[str]:
    """Locate `uv` on PATH, common user bins, or Basalt's cmake build cache."""
    found = shutil.which("uv")
    if found:
        return found
    for cand in (Path("/root/.local/bin/uv"), Path("/usr/local/bin/uv")):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    build_uv_root = WORK / "basalt-src" / "build" / "uv"
    if build_uv_root.is_dir():
        for p in sorted(build_uv_root.rglob("uv")):
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    return None


def _python_passes_basalt_env(py_bin: str, pkg_root: Path) -> bool:
    """Return True if `py_bin` can import serve.server AND satisfies serve.doctor uv.lock checks (when present)."""
    has_doctor = (pkg_root / "serve" / "doctor.py").is_file() and (pkg_root / "uv.lock").is_file()
    if has_doctor:
        probe = (
            "import sys; sys.path.insert(0, '.'); "
            "import serve.doctor as d, serve.server; "
            "probs = d.environment_problems(); "
            "raise SystemExit(1 if probs else 0)"
        )
    else:
        probe = "import sys; sys.path.insert(0, '.'); import serve.server"
    return (
        subprocess.call(
            [py_bin, "-c", probe],
            cwd=str(pkg_root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        == 0
    )


def ensure_basalt_python(pkg_root: Path) -> str:
    """Pick or sync a Python interpreter satisfying Basalt `serve.doctor` (uv.lock) and `serve.server`."""
    pkg_venv_py = pkg_root / ".venv" / "bin" / "python"
    candidates = [
        str(pkg_venv_py),
        os.environ.get("BASALT_PYTHON", "").strip(),
        "/opt/envs/basalt/bin/python",
        "/opt/envs/vllm-qwen4/bin/python",
        sys.executable,
    ]
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen or not Path(cand).is_file():
            continue
        seen.add(cand)
        if _python_passes_basalt_env(cand, pkg_root):
            log(f"[boot_g4] basalt python ready: {cand}")
            return cand

    # Modern Basalt (`uv.lock` + `pyproject.toml`): sync locked `.venv` inside `pkg_root` via `uv sync`.
    if (pkg_root / "uv.lock").is_file() and (pkg_root / "pyproject.toml").is_file():
        uv_bin = _find_uv_binary()
        if uv_bin:
            log(f"[boot_g4] syncing locked Basalt .venv via {uv_bin} in {pkg_root}")
            uv_env = os.environ.copy()
            uv_env.pop("UV_PROJECT_ENVIRONMENT", None)
            uv_env.pop("VIRTUAL_ENV", None)
            if sys.version_info >= (3, 12):
                uv_env.setdefault("UV_PYTHON", sys.executable)
            _run_timed_pg(
                [uv_bin, "sync", "--locked", "--inexact", "--no-dev", "--project", str(pkg_root)],
                timeout_sec=300,
                check=True,
                cwd=str(pkg_root),
                env=uv_env,
            )
            if pkg_venv_py.is_file() and _python_passes_basalt_env(str(pkg_venv_py), pkg_root):
                log(f"[boot_g4] basalt python ready (uv.lock synced): {pkg_venv_py}")
                return str(pkg_venv_py)
        # Fallback without uv: create pkg_root/.venv and pip-install the exact versions pinned in uv.lock.
        log(f"[boot_g4] syncing Basalt .venv via pip from uv.lock in {pkg_root}")
        if not pkg_venv_py.is_file():
            _create_venv(pkg_root / ".venv", system_site_packages=False, with_pip=True, preferred_python="3.12")
        locked_out = subprocess.check_output(
            [
                str(pkg_venv_py),
                "-c",
                "import json, sys; from pathlib import Path; sys.path.insert(0, '.'); "
                "import serve.doctor as d; print(json.dumps(d.locked_versions(Path('uv.lock').read_text(encoding='utf-8'))))",
            ],
            cwd=str(pkg_root),
            text=True,
        ).strip()
        locked_map = json.loads(locked_out)
        specs = [f"{name}=={ver}" if ver else name for name, ver in sorted(locked_map.items())]
        if specs:
            _run_timed_pg(
                [str(pkg_venv_py), "-m", "pip", "install", "--no-input", "-q", *specs],
                timeout_sec=300,
                check=True,
            )
        if pkg_venv_py.is_file() and _python_passes_basalt_env(str(pkg_venv_py), pkg_root):
            log(f"[boot_g4] basalt python ready (pip locked): {pkg_venv_py}")
            return str(pkg_venv_py)
        raise SystemExit(
            f"[boot_g4] FATAL: failed to provision Basalt Python environment matching {pkg_root / 'uv.lock'}"
        )

    req = pkg_root / "requirements.txt"
    if req.is_file():
        with _ENV_INSTALL_LOCK:
            uv_bin = _find_uv_binary()
            venv_dir = Path("/opt/envs/basalt")
            venv_py = venv_dir / "bin" / "python"
            if uv_bin:
                if not venv_py.is_file():
                    _create_venv(venv_dir, system_site_packages=False, with_pip=False, preferred_python="3.12")
                _run_timed_pg([uv_bin, "pip", "install", "--python", str(venv_py), "-r", str(req)], timeout_sec=300, check=True)
                return str(venv_py)
            if not venv_py.is_file() or not _venv_has_pip(venv_py):
                _create_venv(venv_dir, system_site_packages=False, with_pip=True, recreate=True)
            _run_timed_pg([str(venv_py), "-m", "pip", "install", "-q", "-r", str(req)], timeout_sec=300, check=True)
            return str(venv_py)
    return sys.executable


def ensure_gateway_python(preferred_python: str) -> str:
    """Return a Python interpreter with aiohttp installed for rag_gateway.py."""
    seen: list[str] = []
    for cand in (preferred_python, "/opt/envs/basalt/bin/python", "/opt/envs/vllm-qwen4/bin/python", sys.executable):
        if cand and cand not in seen and Path(cand).is_file():
            seen.append(cand)
    for cand in seen:
        rc = subprocess.call(
            [cand, "-c", "import aiohttp"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rc == 0:
            log(f"[boot_g4] gateway python ready (aiohttp): {cand}")
            return cand

    target = seen[0] if seen else sys.executable
    with _ENV_INSTALL_LOCK:
        uv_bin = shutil.which("uv")
        log(f"[boot_g4] installing aiohttp into gateway python: {target}")
        if uv_bin:
            _run_timed_pg([uv_bin, "pip", "install", "--python", target, "aiohttp"], timeout_sec=180, check=True)
        else:
            _run_timed_pg([target, "-m", "pip", "install", "-q", "aiohttp"], timeout_sec=180, check=True)
    return target


def _hf_probe_file(
    repo: str,
    filename: str,
    token: str = "",
    *,
    use_cache: bool = True,
) -> tuple[Optional[int], int]:
    """Query HuggingFace resolve HEAD (following same-host redirects). Returns (size_or_None, http_status_or_0)."""
    cache_key = (repo, filename)
    if use_cache:
        with _HF_PROBE_LOCK:
            cached = _HF_PROBE_CACHE.get(cache_key)
            if cached is not None:
                return cached
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    headers = {"User-Agent": "colab-g4-basalt/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, hdrs, newurl):  # noqa: ARG002
            return None

    def _store(size_val: Optional[int], status_val: int) -> tuple[Optional[int], int]:
        if status_val in (200, 301, 302, 303, 307, 308, 401, 403, 404):
            with _HF_PROBE_LOCK:
                _HF_PROBE_CACHE[cache_key] = (size_val, status_val)
        return size_val, status_val

    opener = urllib.request.build_opener(_NoRedirect)
    for _ in range(5):
        req = urllib.request.Request(url, headers=headers, method="HEAD")
        try:
            with opener.open(req, timeout=15) as resp:
                val = resp.headers.get("X-Linked-Size") or resp.headers.get("Content-Length")
                return _store(int(val) if val and val.isdigit() else None, int(resp.status))
        except urllib.error.HTTPError as exc:
            hdrs = exc.headers or {}
            loc = hdrs.get("Location", "")
            if exc.code in (301, 302, 303, 307, 308) and loc:
                if loc.startswith("/"):
                    url = "https://huggingface.co" + loc
                    continue
                val = hdrs.get("X-Linked-Size") or hdrs.get("Content-Length")
                return _store(int(val) if val and val.isdigit() else None, int(exc.code))
            val = hdrs.get("X-Linked-Size")
            return _store(int(val) if val and val.isdigit() else None, int(exc.code))
        except Exception:  # noqa: BLE001
            return None, 0
    return None, 0


def _hf_expected_size(repo: str, filename: str, token: str = "") -> Optional[int]:
    """Query expected byte length from HuggingFace resolve HEAD (X-Linked-Size / Content-Length)."""
    size, _ = _hf_probe_file(repo, filename, token=token)
    return size


def _min_valid_basalt_bytes(model_name: str = MODEL_NAME) -> int:
    """Return minimum valid byte threshold for a complete .basalt weight file (1 GiB only for generic unknown files)."""
    low = (model_name or "").strip().lower()
    if "muse-glimmer" in low or "museglimmer" in low or "glimmer-1.5" in low:
        if "mxfp8" in low:
            return 26 << 30
        if "stq" in low:
            return 9 << 30
        return 16 << 30
    if "mxfp8" in low:
        return 50 << 30
    if "q8ple" in low or "q8_0" in low:
        return 38 << 30
    if low.endswith(".basalt"):
        return 25 << 30
    return 1 << 30


def _has_incomplete_marker_for(target_root: Path, dst: Path) -> bool:
    """Return True if an incomplete/temporary download marker accompanies `dst`."""
    for sib in (
        dst.parent / f".{dst.name}.tmp",
        dst.parent / f"{dst.name}.tmp",
        dst.parent / f"{dst.name}.part",
        dst.parent / f"{dst.name}.incomplete",
        dst.parent / f".{dst.name}.incomplete",
    ):
        if sib.exists():
            return True
    dl_cache = target_root / ".cache" / "huggingface" / "download"
    if dl_cache.is_dir():
        for p in dl_cache.rglob("*.incomplete"):
            if dst.name in p.name or dst.stem in p.name:
                return True
    return False


def _preflight_hf_assets(allow_skip_if_present: bool = False) -> None:
    """Fast HEAD check (<2s) for planned HF downloads so gated/missing files fail before long builds/pulls."""
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    force = os.environ.get("MODEL_FORCE_REDOWNLOAD", "0") == "1"
    checks: list[tuple[str, str, Optional[Path], Path, int, bool]] = []

    if MODEL_SOURCE == "hf":
        checks.append((
            MODEL_HF_REPO,
            MODEL_NAME,
            WORK / MODEL_NAME,
            WORK,
            _min_valid_basalt_bytes(MODEL_NAME),
            False,
        ))
    if LLAMA_RAG_ENABLED:
        checks.append((LLAMA_EMBED_HF_REPO, LLAMA_EMBED_MODEL, WORK / LLAMA_EMBED_MODEL, WORK, 100 << 20, True))
        checks.append((LLAMA_RERANK_HF_REPO, LLAMA_RERANK_MODEL, WORK / LLAMA_RERANK_MODEL, WORK, 100 << 20, True))
    if COMFYUI_ENABLED:
        models_root = COMFYUI_DIR / "models"
        for repo, hf_path, target_path, approx_bytes in _iter_comfyui_pack_files(COMFYUI_DIR):
            min_valid = max(10 << 20, int(approx_bytes * 0.9))
            cand_path = target_path if target_path.is_file() else (models_root / hf_path)
            checks.append((repo, hf_path, cand_path, models_root, min_valid, False))

    pending: list[tuple[str, str, bool]] = []
    for repo, fname, local_path, target_root, min_valid_bytes, case_fallback in checks:
        if not force:
            if (
                local_path is not None
                and local_path.is_file()
                and local_path.stat().st_size >= min_valid_bytes
                and not _has_incomplete_marker_for(target_root, local_path)
            ):
                continue
            if case_fallback and allow_skip_if_present and target_root.is_dir():
                want_norm = _norm_gguf_name(fname)
                if any(
                    c.is_file()
                    and _norm_gguf_name(c.name) == want_norm
                    and c.stat().st_size >= min_valid_bytes
                    and not _has_incomplete_marker_for(target_root, c)
                    for c in target_root.glob("*.gguf")
                ):
                    continue
        pending.append((repo, fname, case_fallback))

    if not pending:
        return

    def _probe_one(item: tuple[str, str, bool]) -> tuple[str, str, int]:
        repo, fname, case_fallback = item
        _, status = _hf_probe_file(repo, fname, token=hf_token)
        if status == 404 and case_fallback:
            resolved = _resolve_hf_gguf_filename(repo, fname, token=hf_token)
            if resolved and resolved != fname:
                _, status = _hf_probe_file(repo, resolved, token=hf_token)
                fname = resolved
        return repo, fname, status

    max_w = min(8, len(pending))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as probe_pool:
        results = list(probe_pool.map(_probe_one, pending))

    for repo, fname, status in results:
        if status in (401, 403):
            hint = (
                "HF_TOKEN is not set — run /hf in Telegram to authorize"
                if not hf_token
                else "check HF_TOKEN permissions and accept the repo license on HuggingFace"
            )
            raise SystemExit(
                f"[boot_g4] FATAL: HuggingFace repo requires authorization (HTTP {status}) for {repo}/{fname} ({hint})"
            )
        if status == 404:
            raise SystemExit(
                f"[boot_g4] FATAL: HuggingFace file not found (HTTP 404): {repo}/{fname}"
            )


def _resolve_script_python(cli_path: Path) -> Optional[str]:
    """Resolve the actual Python interpreter backing a CLI wrapper script (handles #!/usr/bin/env python3)."""
    try:
        with open(cli_path, "rb") as fh:
            first_line = fh.readline(512)
        if first_line.startswith(b"#!"):
            toks = shlex.split(first_line[2:].decode("utf-8", errors="ignore").strip())
            if toks:
                if Path(toks[0]).name == "env":
                    idx = 1
                    while idx < len(toks) and toks[idx].startswith("-"):
                        idx += 1
                    if idx < len(toks):
                        found = shutil.which(toks[idx])
                        if found and Path(found).is_file():
                            return found
                elif Path(toks[0]).is_file():
                    return toks[0]
    except OSError:
        pass
    for sib in ("python", "python3"):
        cand = cli_path.parent / sib
        if cand.is_file():
            return str(cand)
    return None


def _python_has_hf_xet(py_bin: str) -> bool:
    if not py_bin or not Path(py_bin).is_file():
        return False
    try:
        rc = subprocess.call(
            [py_bin, "-c", "import huggingface_hub, hf_xet"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return rc == 0
    except Exception:  # noqa: BLE001
        return False


def _ensure_hf_tooling() -> tuple[Optional[str], str]:
    """Return (hf_cli_path_or_None, python_with_huggingface_hub_and_hf_xet), cached per process."""
    global _HF_TOOLING_CACHE
    with _HF_TOOL_LOCK:
        if _HF_TOOLING_CACHE is not None:
            cached_cli, cached_py = _HF_TOOLING_CACHE
            if cached_py and Path(cached_py).is_file() and (cached_cli is None or Path(cached_cli).is_file()):
                return cached_cli, cached_py

        def _cache_ret(cli_p: Optional[str], py_p: str) -> tuple[Optional[str], str]:
            global _HF_TOOLING_CACHE
            _HF_TOOLING_CACHE = (cli_p, py_p)
            return cli_p, py_p

        for cand in ("/opt/envs/basalt/bin/hf", "/opt/envs/vllm-qwen4/bin/hf", shutil.which("hf") or ""):
            if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
                py_cand = _resolve_script_python(Path(cand))
                if py_cand and _python_has_hf_xet(py_cand):
                    return _cache_ret(cand, py_cand)

        for py_cand in (
            os.environ.get("BASALT_PYTHON", "").strip(),
            "/opt/envs/basalt/bin/python",
            "/opt/envs/vllm-qwen4/bin/python",
            sys.executable,
        ):
            if _python_has_hf_xet(py_cand):
                hf_sib = Path(py_cand).parent / "hf"
                return _cache_ret(str(hf_sib) if hf_sib.is_file() else None, py_cand)

        with _ENV_INSTALL_LOCK:
            venv_dir = Path("/opt/envs/basalt")
            venv_py = venv_dir / "bin" / "python"
            if _python_has_hf_xet(str(venv_py)):
                hf_sib = venv_dir / "bin" / "hf"
                return _cache_ret(str(hf_sib) if hf_sib.is_file() else None, str(venv_py))
            uv_bin = shutil.which("uv")
            log("[boot_g4] installing huggingface_hub[hf_xet] into /opt/envs/basalt")
            if uv_bin:
                if not venv_py.is_file():
                    _create_venv(venv_dir, system_site_packages=False, with_pip=False, preferred_python="3.12")
                _run_timed_pg(
                    [uv_bin, "pip", "install", "--python", str(venv_py), "huggingface_hub[hf_xet]"],
                    timeout_sec=180,
                    check=True,
                )
            else:
                has_pip = venv_py.is_file() and (
                    subprocess.call(
                        [str(venv_py), "-m", "pip", "--version"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    == 0
                )
                if not has_pip:
                    _create_venv(venv_dir, system_site_packages=False, with_pip=True, recreate=True)
                _run_timed_pg(
                    [str(venv_py), "-m", "pip", "install", "-q", "huggingface_hub[hf_xet]"],
                    timeout_sec=180,
                    check=True,
                )
            hf_sib = venv_dir / "bin" / "hf"
            return _cache_ret(str(hf_sib) if hf_sib.is_file() else None, str(venv_py))


def _file_written_bytes(path: Path) -> int:
    """Return actual allocated disk bytes for sparse pre-allocated files (e.g. hf_xet .incomplete)."""
    try:
        st = path.stat()
    except OSError:
        return 0
    blocks = getattr(st, "st_blocks", 0)
    if blocks > 0:
        return min(st.st_size, blocks * 512)
    return st.st_size


def _sum_dir_bytes(root: Path) -> int:
    total = 0
    if not root.is_dir():
        return 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            total += _file_written_bytes(Path(dirpath) / fname)
    return total


def _measure_hf_progress_bytes(target_root: Path, dst: Path, extra_cache_dirs: list[Path]) -> tuple[int, int]:
    """Return (file_bytes_for_display, total_disk_activity_bytes) for an active HF download."""
    file_bytes = _file_written_bytes(dst) if dst.is_file() else 0
    dl_cache = target_root / ".cache" / "huggingface" / "download"
    all_incomplete_bytes = 0
    matched_incomplete_bytes = 0
    if dl_cache.is_dir():
        for p in dl_cache.rglob("*.incomplete"):
            sz = _file_written_bytes(p)
            if sz <= 0:
                continue
            all_incomplete_bytes += sz
            if dst.name in p.name or dst.stem in p.name:
                matched_incomplete_bytes += sz
    if file_bytes == 0:
        file_bytes = matched_incomplete_bytes if matched_incomplete_bytes > 0 else all_incomplete_bytes
    activity_bytes = file_bytes + all_incomplete_bytes
    for cdir in extra_cache_dirs:
        activity_bytes += _sum_dir_bytes(cdir)
    return file_bytes, activity_bytes


def _read_proc_tree_write_bytes(root_pid: int) -> int:
    """Sum Linux storage write_bytes (never rchar/wchar) across root_pid and all descendants."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0
    seen: set[int] = set()
    queue = [root_pid]
    total = 0
    while queue:
        pid = queue.pop()
        if pid in seen:
            continue
        seen.add(pid)
        io_file = proc_root / str(pid) / "io"
        try:
            for line in io_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("write_bytes:"):
                    total += int(line.split(":", 1)[1].strip())
                    break
        except (OSError, ValueError):
            pass
        task_dir = proc_root / str(pid) / "task"
        try:
            for child_file in task_dir.glob("*/children"):
                for tok in child_file.read_text(encoding="utf-8", errors="ignore").split():
                    if tok.isdigit():
                        cpid = int(tok)
                        if cpid not in seen:
                            queue.append(cpid)
        except OSError:
            pass
    return total


def _has_incomplete_hf_downloads(work_dir: Path) -> bool:
    cache_dir = work_dir / ".cache"
    if not cache_dir.is_dir():
        return False
    return any(cache_dir.rglob("*.incomplete"))


def _norm_gguf_name(name: str) -> str:
    return re.sub(r"[-_.]", "", Path(name).name).lower()


def _resolve_hf_gguf_filename(repo: str, filename: str, token: str = "") -> Optional[str]:
    """Query HF repo file listing and find exact or case/punctuation-insensitive GGUF match."""
    url = f"https://huggingface.co/api/models/{repo}/tree/main"
    headers = {"User-Agent": "colab-g4-basalt/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
            entries = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(entries, list):
        return None

    ggufs = [
        str(item["path"])
        for item in entries
        if isinstance(item, dict) and str(item.get("path", "")).lower().endswith(".gguf")
    ]
    target_low = filename.lower()
    for cand in ggufs:
        if Path(cand).name.lower() == target_low or cand.lower() == target_low:
            return cand
    target_norm = _norm_gguf_name(filename)
    for cand in ggufs:
        if _norm_gguf_name(cand) == target_norm:
            return cand
    return None


def _cleanup_hf_caches(extra_dir: Optional[Path] = None, *, local_only: bool = False) -> None:
    """Remove HuggingFace xet/download staging caches to prevent 2x disk usage on 180 GB NVMe."""
    candidates: list[Path] = []
    if local_only:
        if extra_dir is not None:
            candidates.append(extra_dir / ".cache")
    else:
        candidates = [
            WORK / ".cache",
            Path.home() / ".cache" / "huggingface" / "xet",
            Path.home() / ".cache" / "huggingface" / "hub",
        ]
        if extra_dir is not None:
            candidates.append(extra_dir / ".cache")
    seen: set[Path] = set()
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)
        if p.is_dir():
            try:
                shutil.rmtree(p, ignore_errors=True)
            except OSError:
                pass


def _run_hf_download_with_watchdog(
    *,
    label: str,
    build_cmd_env: Callable[[int, dict[str, str]], tuple[list[str], dict[str, str]]],
    measure_fn: Callable[[], tuple[int, int]],
    base_env: dict[str, str],
    expected_size: Optional[int] = None,
) -> tuple[int, bool]:
    """Run a HuggingFace transfer subprocess with progress heartbeat, stall watchdog, retries & HTTPS fallback."""
    stalled = False
    stalled_before = False
    last_rc = 1
    for attempt in range(1, HF_DOWNLOAD_RETRIES + 1):
        attempt_env = base_env.copy()
        if stalled_before and attempt == HF_DOWNLOAD_RETRIES:
            attempt_env["HF_HUB_DISABLE_XET"] = "1"
            attempt_env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            log(
                f"[boot_g4] retrying {label} (attempt {attempt}/{HF_DOWNLOAD_RETRIES}) "
                "with standard HTTPS range-resume fallback (HF_HUB_DISABLE_XET=1)"
            )
        elif attempt > 1:
            log(f"[boot_g4] retrying {label} (attempt {attempt}/{HF_DOWNLOAD_RETRIES})...")

        cmd, attempt_env = build_cmd_env(attempt, attempt_env)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            env=attempt_env,
            start_new_session=True,
        )
        with _CHILD_PGIDS_LOCK:
            _ACTIVE_CHILD_PGIDS.add(proc.pid)

        stalled = False
        now_m = time.monotonic()
        attempt_start_m = now_m
        last_hb_m = now_m
        last_progress_m = now_m
        init_file_b, last_act_b = measure_fn()
        last_hb_file_b = init_file_b
        last_io_w = _read_proc_tree_write_bytes(proc.pid)

        try:
            while proc.poll() is None:
                time.sleep(5)
                if proc.poll() is not None:
                    break
                now_m = time.monotonic()
                cur_file_b, cur_act_b = measure_fn()
                cur_io_w = _read_proc_tree_write_bytes(proc.pid)

                if (
                    cur_act_b - last_act_b >= HF_DOWNLOAD_MIN_DELTA_BYTES
                    or cur_io_w - last_io_w >= HF_DOWNLOAD_MIN_DELTA_BYTES
                ):
                    last_act_b = max(last_act_b, cur_act_b)
                    last_io_w = max(last_io_w, cur_io_w)
                    last_progress_m = now_m

                if now_m - last_hb_m >= HF_DOWNLOAD_PROGRESS_SEC:
                    dt_hb = max(now_m - last_hb_m, 1e-6)
                    delta_file = max(cur_file_b - last_hb_file_b, 0)
                    speed_mibs = (delta_file / (1024 * 1024)) / dt_hb
                    cur_gib = cur_file_b / (1024**3)
                    if expected_size:
                        tot_gib = expected_size / (1024**3)
                        log(
                            f"[boot_g4] downloading {label}: "
                            f"{cur_gib:.1f}/{tot_gib:.1f} GiB ({speed_mibs:.1f} MiB/s)"
                        )
                    else:
                        log(
                            f"[boot_g4] downloading {label}: "
                            f"{cur_gib:.1f} GiB ({speed_mibs:.1f} MiB/s)"
                        )
                    last_hb_m = now_m
                    last_hb_file_b = cur_file_b

                if now_m - last_progress_m >= HF_DOWNLOAD_STALL_SEC:
                    stalled = True
                    stalled_before = True
                    idle_sec = int(now_m - last_progress_m)
                    elapsed_sec = int(now_m - attempt_start_m)
                    log(
                        f"[boot_g4] WARNING: download stalled for {idle_sec}s "
                        f"(elapsed={elapsed_sec}s, file={cur_file_b / (1024**3):.2f} GiB) "
                        f"on {label}; terminating stalled transfer"
                    )
                    _kill_pgid(proc.pid, proc=proc)
                    try:
                        proc.wait(timeout=5)
                    except Exception:  # noqa: BLE001
                        pass
                    break
            last_rc = proc.returncode if proc.returncode is not None else 1
        finally:
            with _CHILD_PGIDS_LOCK:
                _ACTIVE_CHILD_PGIDS.discard(proc.pid)

        if not stalled and last_rc == 0:
            break
        if attempt < HF_DOWNLOAD_RETRIES:
            time.sleep(min(5 * attempt, 15))
    return last_rc, stalled


def _download_from_hf(
    repo: str,
    filename: str,
    *,
    min_skip_bytes: int,
    allow_skip_if_present: bool = False,
    case_insensitive_fallback: bool = False,
    dest_dir: Optional[Path] = None,
    clear_cache_after: bool = False,
) -> Path:
    target_root = dest_dir or WORK
    target_root.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    force = os.environ.get("MODEL_FORCE_REDOWNLOAD", "0") == "1"

    effective_name = filename
    dst = target_root / effective_name

    if allow_skip_if_present and not force:
        if (
            dst.is_file()
            and dst.stat().st_size >= min_skip_bytes
            and not _has_incomplete_marker_for(target_root, dst)
        ):
            log(
                f"[boot_g4] reusing staged asset for fast restart: {dst} "
                f"({dst.stat().st_size / (1024**3):.2f} GiB)"
            )
            return dst
        if case_insensitive_fallback:
            want_norm = _norm_gguf_name(filename)
            for cand in sorted(target_root.glob("*.gguf")):
                if (
                    cand.is_file()
                    and _norm_gguf_name(cand.name) == want_norm
                    and cand.stat().st_size >= min_skip_bytes
                    and not _has_incomplete_marker_for(target_root, cand)
                ):
                    log(
                        f"[boot_g4] reusing staged GGUF for fast restart: {cand} "
                        f"({cand.stat().st_size / (1024**3):.2f} GiB)"
                    )
                    return cand

    expected_size, probe_status = _hf_probe_file(repo, effective_name, token=hf_token)
    if expected_size is None and case_insensitive_fallback:
        resolved = _resolve_hf_gguf_filename(repo, effective_name, token=hf_token)
        if resolved and resolved != effective_name:
            log(f"[boot_g4] resolved HF GGUF path: {repo}/{effective_name} -> {resolved}")
            effective_name = resolved
            dst = target_root / effective_name
            expected_size, probe_status = _hf_probe_file(repo, effective_name, token=hf_token)

    if dst.is_file() and not force:
        local_sz = dst.stat().st_size
        if expected_size is not None and local_sz == expected_size and not _has_incomplete_marker_for(target_root, dst):
            log(
                f"[boot_g4] HF asset already staged ({local_sz / (1024**3):.2f} GiB, "
                f"size matches), skipping download: {dst.name}"
            )
            return dst
        if (
            expected_size is None
            and local_sz >= min_skip_bytes
            and not _has_incomplete_marker_for(target_root, dst)
        ):
            log(
                f"[boot_g4] HF asset already staged ({local_sz / (1024**3):.2f} GiB), "
                f"skipping download: {dst.name}"
            )
            return dst

    if probe_status in (401, 403):
        hint = (
            "HF_TOKEN is not set — run /hf in Telegram to authorize"
            if not hf_token
            else "check HF_TOKEN permissions and accept the repo license on HuggingFace"
        )
        raise SystemExit(
            f"[boot_g4] FATAL: HuggingFace access denied (HTTP {probe_status}) for {repo}/{effective_name} ({hint})"
        )
    if probe_status == 404:
        raise SystemExit(
            f"[boot_g4] FATAL: HuggingFace file not found (HTTP 404): {repo}/{effective_name}"
        )

    hf_cli, hf_py = _ensure_hf_tooling()
    dl_env = os.environ.copy()
    # Give each concurrent download task its own temporary HF_XET_CACHE subdir so parallel Basalt/RAG pulls never race.
    xet_parent = target_root / ".cache" / "huggingface" / "xet_tasks"
    xet_parent.mkdir(parents=True, exist_ok=True)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", dst.stem)[:24] or "hf"
    isolated_xet = Path(tempfile.mkdtemp(prefix=f"{safe_stem}_", dir=str(xet_parent)))
    dl_env.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "2147483648")
    dl_env["HF_XET_CACHE"] = str(isolated_xet)
    dl_env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    dl_env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    dl_env.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    if hf_token:
        dl_env["HF_TOKEN"] = hf_token

    xet_dirs = [isolated_xet]
    size_hint = f"{expected_size / (1024**3):.2f} GiB" if expected_size else "unknown size"
    log(f"[boot_g4] downloading {repo}/{effective_name} ({size_hint}) via HuggingFace hf_xet...")
    t0 = time.time()

    def _build_file_cmd(_attempt: int, attempt_env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
        if hf_cli:
            return [hf_cli, "download", repo, effective_name, "--local-dir", str(target_root)], attempt_env
        attempt_env.update({"_HF_REPO": repo, "_HF_FILE": effective_name, "_HF_DIR": str(target_root)})
        return [
            hf_py,
            "-c",
            (
                "import os; from huggingface_hub import hf_hub_download; "
                "p = hf_hub_download(repo_id=os.environ['_HF_REPO'], "
                "filename=os.environ['_HF_FILE'], local_dir=os.environ['_HF_DIR']); "
                "print('downloaded:', p)"
            ),
        ], attempt_env

    try:
        last_rc, stalled = _run_hf_download_with_watchdog(
            label=dst.name,
            build_cmd_env=_build_file_cmd,
            measure_fn=lambda: _measure_hf_progress_bytes(target_root, dst, xet_dirs),
            base_env=dl_env,
            expected_size=expected_size,
        )
        if last_rc != 0 or stalled:
            reason = f"stalled after {HF_DOWNLOAD_RETRIES} attempts" if stalled else f"exit={last_rc}"
            raise SystemExit(
                f"[boot_g4] FATAL: HuggingFace download failed for {repo}/{effective_name} ({reason})"
            )
    finally:
        shutil.rmtree(isolated_xet, ignore_errors=True)
        if clear_cache_after:
            _cleanup_hf_caches(target_root, local_only=True)

    if not dst.is_file() or dst.stat().st_size <= 0:
        raise SystemExit(f"[boot_g4] HF download completed but missing output file: {dst}")

    dt = max(time.time() - t0, 1e-6)
    final_sz = dst.stat().st_size
    if expected_size is not None and final_sz != expected_size:
        raise SystemExit(
            f"[boot_g4] HF download size mismatch for {dst}: got {final_sz}, expected {expected_size}"
        )
    log(
        f"[boot_g4] HF download done in {dt:.1f}s "
        f"({(final_sz / (1024 * 1024)) / dt:.1f} MiB/s) -> {dst}"
    )
    return dst


def download_model_hf() -> Path:
    return _download_from_hf(
        MODEL_HF_REPO,
        MODEL_NAME,
        min_skip_bytes=_min_valid_basalt_bytes(MODEL_NAME),
        allow_skip_if_present=False,
        case_insensitive_fallback=False,
        clear_cache_after=False,
    )


def download_gguf_hf(repo: str, filename: str, *, allow_skip_if_present: bool = False) -> Path:
    return _download_from_hf(
        repo,
        filename,
        min_skip_bytes=100 << 20,
        allow_skip_if_present=allow_skip_if_present,
        case_insensitive_fallback=True,
        clear_cache_after=False,
    )


def _parse_extra_lora_specs(raw: str = COMFYUI_EXTRA_LORAS) -> list[tuple[str, str, str]]:
    """Parse COMFYUI_EXTRA_LORAS ('owner/repo:path/to/file.safetensors,...') strictly rejecting unsafe paths/extensions."""
    out: list[tuple[str, str, str]] = []
    if not raw.strip():
        return out
    seen: set[str] = set()
    for part in raw.split(","):
        spec = part.strip()
        if not spec:
            continue
        if ":" not in spec:
            raise SystemExit(
                f"[boot_g4] FATAL: invalid COMFYUI_EXTRA_LORAS entry {spec!r} "
                "(expected 'owner/repo:path/to/lora.safetensors')"
            )
        repo, hf_path = spec.split(":", 1)
        repo = repo.strip()
        hf_path = hf_path.strip().lstrip("/")
        if not re.match(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", repo):
            raise SystemExit(f"[boot_g4] FATAL: invalid HF repo in COMFYUI_EXTRA_LORAS: {repo!r}")
        if not hf_path or ".." in Path(hf_path).parts or not hf_path.lower().endswith(".safetensors"):
            raise SystemExit(
                f"[boot_g4] FATAL: invalid LoRA path in COMFYUI_EXTRA_LORAS (must be .safetensors): {hf_path!r}"
            )
        basename = Path(hf_path).name
        if basename in seen:
            continue
        seen.add(basename)
        out.append((repo, hf_path, f"models/loras/{basename}"))
    return out


def _iter_comfyui_pack_files(comfy_dir: Path, packs_raw: str = COMFYUI_PACKS) -> list[tuple[str, str, Path, int]]:
    items: list[tuple[str, str, Path, int]] = []
    seen_targets: set[str] = set()
    for pack_name in resolve_comfyui_packs(packs_raw):
        for repo, hf_path, rel_target, approx_bytes in COMFYUI_PACK_SPECS[pack_name]:
            if rel_target in seen_targets:
                continue
            seen_targets.add(rel_target)
            items.append((repo, hf_path, comfy_dir / rel_target, approx_bytes))
    for repo, hf_path, rel_target in _parse_extra_lora_specs():
        if rel_target in seen_targets:
            continue
        seen_targets.add(rel_target)
        items.append((repo, hf_path, comfy_dir / rel_target, 500_000_000))
    return items


def _estimate_missing_model_bytes(comfy_dir: Path) -> int:
    """Estimate bytes still missing on disk for Basalt + RAG + selected ComfyUI + Audio model packs."""
    need = 0
    basalt_dst = WORK / MODEL_NAME
    min_basalt = _min_valid_basalt_bytes(MODEL_NAME)
    if not (
        basalt_dst.is_file()
        and basalt_dst.stat().st_size >= min_basalt
        and not _has_incomplete_marker_for(WORK, basalt_dst)
    ):
        low = MODEL_NAME.lower()
        if MODEL_ARCH == "museglimmer":
            if "mxfp8" in low:
                need += 32_000_000_000
            elif "stq" in low:
                need += 16_000_000_000
            else:
                need += 21_000_000_000
        elif "mxfp8" in low:
            need += 62_000_000_000
        elif "q8_0" in low or "q8ple" in low:
            need += 45_000_000_000
        else:
            need += 35_000_000_000

    if LLAMA_RAG_ENABLED:
        for fname in (LLAMA_EMBED_MODEL, LLAMA_RERANK_MODEL):
            want_norm = _norm_gguf_name(fname)
            present = any(
                c.is_file() and _norm_gguf_name(c.name) == want_norm and c.stat().st_size > (100 << 20)
                for c in WORK.glob("*.gguf")
            )
            if not present:
                need += 3_400_000_000 if "q6" in fname.lower() else 4_350_000_000

    if COMFYUI_ENABLED:
        for _repo, _hf_path, target_path, approx_bytes in _iter_comfyui_pack_files(comfy_dir):
            if not (target_path.is_file() and target_path.stat().st_size >= int(approx_bytes * 0.9)):
                need += approx_bytes

    if AUDIO_ENABLED:
        for mid in resolve_audio_packs(AUDIO_PACKS):
            _repo, dir_name, _kind, approx_bytes = AUDIO_PACK_SPECS[mid]
            target_dir = AUDIO_MODELS_DIR / dir_name
            ready_marker = target_dir / ".download_ok"
            if not (
                ready_marker.is_file()
                and any(target_dir.glob("*.safetensors"))
                and not _has_incomplete_hf_downloads(target_dir)
            ):
                need += approx_bytes
    return need


def _prune_inactive_models_for_space(comfy_dir: Path) -> int:
    """Stop active model servers and delete inactive .basalt/.gguf weights + caches to reclaim disk."""
    _stop_old_comfyui()
    _stop_old_basalt((PORT, BASALT_INTERNAL_PORT))
    _kill_named_service(
        "llama-embed",
        (rf"llama-server.*--port[[:space:]]+{LLAMA_EMBED_PORT}\b",),
        "llama_embed.pid",
        wait_port=LLAMA_EMBED_PORT,
    )
    _kill_named_service(
        "llama-rerank",
        (rf"llama-server.*--port[[:space:]]+{LLAMA_RERANK_PORT}\b",),
        "llama_rerank.pid",
        wait_port=LLAMA_RERANK_PORT,
    )

    freed = 0
    keep_basalt = {MODEL_NAME}
    keep_gguf_norm = (
        {_norm_gguf_name(LLAMA_EMBED_MODEL), _norm_gguf_name(LLAMA_RERANK_MODEL)}
        if LLAMA_RAG_ENABLED
        else set()
    )
    if WORK.is_dir():
        for p in WORK.iterdir():
            if not p.is_file():
                continue
            name = p.name
            drop = False
            if name.endswith((".basalt", ".basalt.tmp", ".basalt.part")):
                stem = re.sub(r"\.(tmp|part)$", "", name)
                drop = stem not in keep_basalt and name not in keep_basalt
            elif name.endswith((".gguf", ".gguf.tmp", ".gguf.part")):
                stem = re.sub(r"\.(tmp|part)$", "", name)
                drop = _norm_gguf_name(stem) not in keep_gguf_norm
            if drop:
                try:
                    sz = p.stat().st_size
                    p.unlink()
                    freed += sz
                    log(f"[boot_g4] auto-pruned inactive weight {p.name} (freed {sz / (1024**3):.2f} GiB)")
                except OSError as exc:
                    log(f"[boot_g4] WARNING: failed to prune {p.name}: {exc}")

    _cleanup_hf_caches(comfy_dir / "models")
    comfy_temp = comfy_dir / "temp"
    if comfy_temp.is_dir():
        shutil.rmtree(comfy_temp, ignore_errors=True)
    # Reclaim intermediate CMake/source build directories once packaged binaries already exist.
    for pkg_marker, build_dir in (
        (WORK / "basalt_pkg" / "bin" / "basalt", WORK / "basalt-src" / "build"),
        (WORK / "llama_pkg" / "bin" / "llama-server", WORK / "llama.cpp-src" / "build"),
    ):
        if pkg_marker.is_file() and build_dir.is_dir():
            shutil.rmtree(build_dir, ignore_errors=True)
            log(f"[boot_g4] cleaned intermediate build dir: {build_dir}")
    return freed


def _prune_inactive_comfy_packs_for_space(comfy_dir: Path) -> int:
    """Second-tier disk reclamation: delete managed ComfyUI pack weights that are no longer selected."""
    keep_rel = {
        rel_target
        for pack_name in (resolve_comfyui_packs(COMFYUI_PACKS) if COMFYUI_ENABLED else ())
        for _repo, _hf_path, rel_target, _approx in COMFYUI_PACK_SPECS[pack_name]
    }
    if COMFYUI_ENABLED:
        keep_rel |= {rel_target for _, _, rel_target in _parse_extra_lora_specs()}
    freed = 0
    for pack_files in COMFYUI_PACK_SPECS.values():
        for _repo, _hf_path, rel_target, _approx in pack_files:
            if rel_target in keep_rel:
                continue
            p = comfy_dir / rel_target
            if p.is_file():
                try:
                    sz = p.stat().st_size
                    p.unlink()
                    freed += sz
                    log(f"[boot_g4] auto-pruned inactive ComfyUI asset {rel_target} (freed {sz / (1024**3):.2f} GiB)")
                except OSError as exc:
                    log(f"[boot_g4] WARNING: failed to prune {rel_target}: {exc}")
    _cleanup_hf_caches(comfy_dir / "models")
    return freed


def ensure_disk_headroom_for_models(comfy_dir: Path) -> None:
    """Verify NVMe has sufficient free space before pulling large weights; auto-prune stale weights if tight."""
    WORK.mkdir(parents=True, exist_ok=True)
    missing_bytes = _estimate_missing_model_bytes(comfy_dir)
    if missing_bytes <= 0:
        return
    safety_margin = 10 * (1024**3)
    required = missing_bytes + safety_margin
    free_before = shutil.disk_usage(WORK).free
    if free_before >= required:
        log(
            f"[boot_g4] disk headroom OK: free={free_before / (1024**3):.1f} GiB >= "
            f"est_need={missing_bytes / (1024**3):.1f} GiB + 10 GiB margin"
        )
        return

    log(
        f"[boot_g4] disk headroom tight (free={free_before / (1024**3):.1f} GiB, "
        f"need≈{required / (1024**3):.1f} GiB); cleaning caches"
        + (" and inactive weights" if AUTO_PRUNE_INACTIVE_MODELS else "")
    )
    _cleanup_hf_caches(comfy_dir / "models")
    if AUTO_PRUNE_INACTIVE_MODELS:
        _prune_inactive_models_for_space(comfy_dir)
        if shutil.disk_usage(WORK).free < required:
            _prune_inactive_comfy_packs_for_space(comfy_dir)
    free_after = shutil.disk_usage(WORK).free
    if free_after < required:
        raise SystemExit(
            f"[boot_g4] FATAL: insufficient disk space in {WORK}: "
            f"free={free_after / (1024**3):.1f} GiB < required≈{required / (1024**3):.1f} GiB "
            f"(missing models≈{missing_bytes / (1024**3):.1f} GiB + 10 GiB margin). "
            "Prune unused weights or switch COMFYUI_PACKS=qwen_image|noobai|ltx25_unc|none."
        )
    log(f"[boot_g4] disk headroom recovered: free={free_after / (1024**3):.1f} GiB")


def _ensure_system_site_venv(venv_dir: Path) -> Path:
    """Create or verify a --system-site-packages venv matching Colab's system Python + pip."""
    venv_py = venv_dir / "bin" / "python"
    need_venv = not venv_py.is_file()
    if not need_venv:
        has_pip = (
            subprocess.call(
                [str(venv_py), "-m", "pip", "--version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            == 0
        )
        same_py = (
            subprocess.call(
                [
                    str(venv_py),
                    "-c",
                    f"import sys; assert sys.version_info[:2] == ({sys.version_info.major}, {sys.version_info.minor})",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            == 0
        )
        if not has_pip or not same_py:
            log(f"[boot_g4] recreating {venv_dir} venv to match Colab system Python + pip")
            shutil.rmtree(venv_dir, ignore_errors=True)
            need_venv = True
    if need_venv:
        _create_venv(venv_dir, system_site_packages=True, with_pip=True)
    return venv_py


def _probe_venv_python(
    venv_py: Path,
    code: str,
    *,
    label: str,
    timeout_sec: int = 300,
    attempts: int = 2,
) -> subprocess.CompletedProcess[str]:
    """Run a python snippet inside a venv with a generous timeout and one warm-cache retry.

    A cold `import torch` right after a multi-GB install has to read thousands of freshly
    written files; while the rest of the parallel boot stage saturates disk/CPU that can take
    far longer than a minute, so a fixed 60s cut-off used to abort an otherwise healthy boot.
    Each attempt gets `timeout_sec`; a timed-out attempt is retried with the page cache already
    warm. Only a repeated timeout is fatal here (non-zero exits are returned to the caller).
    """
    last_elapsed = 0.0
    for attempt in range(1, attempts + 1):
        t0 = time.time()
        try:
            proc = subprocess.run(
                [str(venv_py), "-c", code],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            last_elapsed = time.time() - t0
            log(
                f"[boot_g4] WARNING: {label} check attempt {attempt}/{attempts} "
                f"timed out after {last_elapsed:.0f}s (limit {timeout_sec}s); retrying with warm cache"
            )
            continue
        elapsed = time.time() - t0
        log(f"[boot_g4] {label} check completed in {elapsed:.1f}s (rc={proc.returncode})")
        return proc
    raise SystemExit(
        f"[boot_g4] FATAL: {label} check timed out after {last_elapsed:.0f}s on all {attempts} attempts "
        f"(limit {timeout_sec}s each) for {venv_py}"
    )


def _verify_venv_import(
    venv_py: Path,
    code: str,
    *,
    label: str,
    timeout_sec: int = 300,
    attempts: int = 2,
) -> None:
    """Fatal-on-failure verification import inside a freshly provisioned venv."""
    proc = _probe_venv_python(
        venv_py, code, label=label, timeout_sec=timeout_sec, attempts=attempts
    )
    if proc.returncode != 0:
        tail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-1200:]
        raise SystemExit(
            f"[boot_g4] FATAL: {label} failed (rc={proc.returncode}) for {venv_py}: {tail}"
        )


def _pip_install_system_site(
    venv_py: Path,
    pip_args: list[str],
    *,
    timeout_sec: int = 600,
    prefer_uv: bool = True,
) -> None:
    """Install packages into a --system-site-packages venv, uv first by default with pip fallback.

    uv deliberately ignores `--system-site-packages` (see astral-sh/uv docs / issue #7358), so
    it re-downloads and re-copies everything Colab already provides — for an audio venv that
    means a duplicate torch + CUDA stack (~3.5 GB) whose first cold import is what blew the old
    60s check. pip treats inherited system packages as already satisfied, so callers that must
    inherit Colab's CUDA PyTorch pass `prefer_uv=False` (pip first, uv as fallback).
    """
    uv_bin = _find_uv_binary()
    uv_cmd = (
        [uv_bin, "pip", "install", "--python", str(venv_py), "--link-mode=copy", *pip_args]
        if uv_bin
        else None
    )
    pip_cmd = [
        str(venv_py),
        "-m",
        "pip",
        "install",
        "--no-input",
        "--disable-pip-version-check",
        "--upgrade-strategy",
        "only-if-needed",
        *pip_args,
    ]
    attempts: list[tuple[str, list[str]]] = []
    if uv_cmd is not None and prefer_uv:
        attempts.append(("uv pip install", uv_cmd))
    attempts.append(("pip install", pip_cmd))
    if uv_cmd is not None and not prefer_uv:
        attempts.append(("uv pip install", uv_cmd))

    last_exc: Optional[BaseException] = None
    for label, cmd in attempts:
        try:
            _run_timed_pg(cmd, timeout_sec=timeout_sec, check=True)
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            log(f"[boot_g4] WARNING: {label} failed for {venv_py.parent.parent} ({exc})")
    raise SystemExit(
        f"[boot_g4] FATAL: package install failed for {venv_py.parent.parent} ({last_exc})"
    )


def _ensure_comfyui_repo() -> tuple[Path, str]:
    """Idempotently clone/update ComfyUI repository under a lock so venv install and model download can run in parallel."""
    with _COMFY_REPO_LOCK:
        _ensure_apt_packages(["git", "ffmpeg"])
        comfy_dir = COMFYUI_DIR
        if (comfy_dir / ".git").is_dir():
            if COMFYUI_REF:
                log(f"[boot_g4] checking out ComfyUI ref={COMFYUI_REF} in {comfy_dir}")
                subprocess.check_call(["git", "-C", str(comfy_dir), "fetch", "--depth", "1", "origin", COMFYUI_REF], timeout=180)
                subprocess.check_call(["git", "-C", str(comfy_dir), "checkout", "--force", "FETCH_HEAD"], timeout=60)
            else:
                log(f"[boot_g4] reusing existing ComfyUI checkout at {comfy_dir}")
        else:
            if comfy_dir.exists():
                shutil.rmtree(comfy_dir)
            log(f"[boot_g4] shallow-cloning {COMFYUI_REPO} -> {comfy_dir}")
            subprocess.check_call(["git", "clone", "--depth", "1", COMFYUI_REPO, str(comfy_dir)], timeout=180)
            if COMFYUI_REF:
                subprocess.check_call(["git", "-C", str(comfy_dir), "fetch", "--depth", "1", "origin", COMFYUI_REF], timeout=180)
                subprocess.check_call(["git", "-C", str(comfy_dir), "checkout", "--force", "FETCH_HEAD"], timeout=60)
        sha = subprocess.check_output(
            ["git", "-C", str(comfy_dir), "rev-parse", "--short", "HEAD"], text=True, timeout=30
        ).strip()
        return comfy_dir, sha


def ensure_comfyui_install() -> tuple[Path, str]:
    """Install/update ComfyUI and return (comfy_dir, python_bin), reusing Colab's CUDA 13 PyTorch."""
    comfy_dir, sha = _ensure_comfyui_repo()
    log(f"[boot_g4] ComfyUI@{sha} ready at {comfy_dir}")

    venv_dir = Path("/opt/envs/comfyui")
    marker = venv_dir / ".comfy_deps_ok"
    # Always create venv from sys.executable (Colab's system Python) with --system-site-packages
    # so Colab's preinstalled CUDA 13 / sm_120 PyTorch is inherited intact (~3.5 GB saved) and pip works.
    venv_py = _ensure_system_site_venv(venv_dir)

    probe_py = (
        "import importlib.metadata, importlib.util, json, torch; "
        "assert torch.cuda.is_available(); "
        "present = {}; "
        "for pkg in ('torch', 'torchvision', 'torchaudio', 'torchsde'):\n"
        "    if importlib.util.find_spec(pkg) is not None:\n"
        "        try:\n"
        "            present[pkg] = importlib.metadata.version(pkg)\n"
        "        except Exception:\n"
        "            present[pkg] = ''\n"
        "print(json.dumps(present))"
    )
    present_torch_pkgs: dict[str, str] = {}
    probe_proc = _probe_venv_python(
        venv_py,
        probe_py,
        label="comfyui system-CUDA-torch probe",
        timeout_sec=300,
        attempts=2,
    )
    has_cuda_torch = probe_proc.returncode == 0
    if not has_cuda_torch:
        log(
            "[boot_g4] comfyui system-CUDA-torch probe failed "
            f"(rc={probe_proc.returncode}): {((probe_proc.stderr or '') + (probe_proc.stdout or '')).strip()[-400:]}"
        )
    if has_cuda_torch:
        try:
            parsed = json.loads((probe_proc.stdout or "").strip().splitlines()[-1])
            if isinstance(parsed, dict):
                present_torch_pkgs = {str(k).lower(): str(v) for k, v in parsed.items()}
        except Exception:  # noqa: BLE001
            present_torch_pkgs = {"torch": ""}

    if not marker.is_file() or os.environ.get("COMFYUI_REINSTALL_DEPS", "0") == "1":
        req_file = comfy_dir / "requirements.txt"
        filtered_req = WORK / ".comfyui_requirements.txt"
        req_lines: list[str] = []
        if req_file.is_file():
            for raw_line in req_file.read_text(encoding="utf-8").splitlines():
                s = raw_line.strip()
                if not s or s.startswith("#"):
                    continue
                low = re.split(r"[<>=!~;\[\s]", s, maxsplit=1)[0].lower()
                # Skip torch packages already satisfied in Colab system site-packages (never blindly skip torchsde).
                if has_cuda_torch and low in present_torch_pkgs:
                    continue
                req_lines.append(s)
        for extra_pkg in ("av", "soundfile"):
            if not any(re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0].lower() == extra_pkg for line in req_lines):
                req_lines.append(extra_pkg)
        filtered_req.write_text("\n".join(req_lines) + "\n", encoding="utf-8")

        log(
            f"[boot_g4] installing ComfyUI dependencies "
            f"(reuse_system_cuda_torch={has_cuda_torch}, inherited={sorted(present_torch_pkgs.keys())})"
        )
        _pip_install_system_site(venv_py, ["-r", str(filtered_req)], timeout_sec=600)
        _verify_venv_import(
            venv_py,
            "import torch, av, soundfile; assert torch.cuda.is_available()",
            label="comfyui install verify",
        )
        marker.write_text(f"{sha}\n", encoding="utf-8")

    return comfy_dir, str(venv_py)


def _ensure_audio_venv(venv_dir: Path, pkg_name: str, extra_pkgs: tuple[str, ...], marker_name: str) -> str:
    """Create an isolated --system-site-packages venv inheriting Colab CUDA PyTorch and install pkg_name."""
    marker = venv_dir / marker_name
    venv_py = _ensure_system_site_venv(venv_dir)

    if not marker.is_file() or os.environ.get("AUDIO_REINSTALL_DEPS", "0") == "1":
        pkgs = [pkg_name, *extra_pkgs]
        log(f"[boot_g4] installing audio deps {pkgs} into {venv_dir} (inheriting Colab system CUDA torch via pip)")
        # prefer_uv=False: uv ignores --system-site-packages and would duplicate torch+CUDA (~3.5 GB)
        # into this venv, which is exactly what made the post-install cold `import torch` exceed 60s.
        _pip_install_system_site(venv_py, pkgs, timeout_sec=600, prefer_uv=False)
        mod_check = pkg_name.replace("-", "_")
        _verify_venv_import(
            venv_py,
            f"import torch, soundfile, {mod_check}; assert torch.cuda.is_available()",
            label=f"audio {pkg_name} install verify",
        )
        marker.write_text(f"{pkg_name}\n", encoding="utf-8")
    return str(venv_py)


def ensure_audio_install() -> tuple[str, str]:
    """Ensure isolated venvs for Qwen3-ASR and/or Qwen3-TTS based on AUDIO_PACKS (installed in parallel)."""
    models = resolve_audio_packs(AUDIO_PACKS)
    need_asr = any(AUDIO_PACK_SPECS[m][2] == "asr" for m in models)
    need_tts = any(AUDIO_PACK_SPECS[m][2] == "tts" for m in models)

    # Best-effort sox binary for qwen-tts audio utilities (bounded apt fallback per rule #387)
    if need_tts and shutil.which("sox") is None:
        _ensure_apt_packages(["sox", "libsox-fmt-all"])

    asr_py = "/opt/envs/qwen-asr/bin/python"
    tts_py = "/opt/envs/qwen-tts/bin/python"
    if need_asr and need_tts:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as apool:
            f_asr = apool.submit(
                _ensure_audio_venv,
                Path("/opt/envs/qwen-asr"),
                "qwen-asr",
                ("soundfile", "librosa"),
                ".qwen_asr_deps_ok",
            )
            f_tts = apool.submit(
                _ensure_audio_venv,
                Path("/opt/envs/qwen-tts"),
                "qwen-tts",
                ("soundfile", "librosa"),
                ".qwen_tts_deps_ok",
            )
            asr_py = f_asr.result()
            tts_py = f_tts.result()
    elif need_asr:
        asr_py = _ensure_audio_venv(
            Path("/opt/envs/qwen-asr"),
            "qwen-asr",
            ("soundfile", "librosa"),
            ".qwen_asr_deps_ok",
        )
    elif need_tts:
        tts_py = _ensure_audio_venv(
            Path("/opt/envs/qwen-tts"),
            "qwen-tts",
            ("soundfile", "librosa"),
            ".qwen_tts_deps_ok",
        )
    return asr_py, tts_py


def stage_audio_models(allow_skip_if_present: bool = False) -> Path:
    """Download required Qwen3-ASR / Qwen3-TTS HuggingFace repos via /opt/envs/basalt hf_xet + stall watchdog."""
    models = resolve_audio_packs(AUDIO_PACKS)
    AUDIO_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not models:
        return AUDIO_MODELS_DIR

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    force = os.environ.get("MODEL_FORCE_REDOWNLOAD", "0") == "1"
    hf_cli, hf_py = _ensure_hf_tooling()

    for mid in models:
        hf_repo, dir_name, _kind, approx_bytes = AUDIO_PACK_SPECS[mid]
        target_dir = AUDIO_MODELS_DIR / dir_name
        ready_marker = target_dir / ".download_ok"
        if (not force) and allow_skip_if_present and ready_marker.is_file() and any(target_dir.glob("*.safetensors")):
            log(f"[boot_g4] audio model {mid} already staged at {target_dir}")
            continue
        if (not force) and ready_marker.is_file() and any(target_dir.glob("*.safetensors")) and not _has_incomplete_hf_downloads(target_dir):
            log(f"[boot_g4] audio model {mid} already staged & complete at {target_dir}")
            continue

        target_dir.mkdir(parents=True, exist_ok=True)
        isolated_xet = target_dir / ".cache" / "huggingface" / "xet"
        dl_env = os.environ.copy()
        dl_env.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "2147483648")
        dl_env["HF_XET_CACHE"] = str(isolated_xet)
        dl_env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        dl_env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
        dl_env.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
        if hf_token:
            dl_env["HF_TOKEN"] = hf_token

        log(f"[boot_g4] downloading audio model {mid} ({hf_repo} -> {target_dir}) via hf_xet...")
        t0 = time.time()

        def _build_snap_cmd(
            _attempt: int,
            attempt_env: dict[str, str],
            _repo: str = hf_repo,
            _tdir: Path = target_dir,
        ) -> tuple[list[str], dict[str, str]]:
            if hf_cli:
                return [
                    hf_cli,
                    "download",
                    _repo,
                    "--local-dir",
                    str(_tdir),
                    "--exclude",
                    "*.msgpack",
                    "--exclude",
                    "*.h5",
                    "--exclude",
                    "*.ot",
                ], attempt_env
            attempt_env.update({"_HF_REPO": _repo, "_HF_DIR": str(_tdir)})
            return [
                hf_py,
                "-c",
                (
                    "import os; from huggingface_hub import snapshot_download; "
                    "snapshot_download(repo_id=os.environ['_HF_REPO'], local_dir=os.environ['_HF_DIR'], "
                    "ignore_patterns=['*.msgpack', '*.h5', '*.ot'])"
                ),
            ], attempt_env

        def _measure_snap(_tdir: Path = target_dir) -> tuple[int, int]:
            sz = _sum_dir_bytes(_tdir)
            return sz, sz

        try:
            last_rc, stalled = _run_hf_download_with_watchdog(
                label=f"{mid} ({dir_name})",
                build_cmd_env=_build_snap_cmd,
                measure_fn=_measure_snap,
                base_env=dl_env,
                expected_size=approx_bytes,
            )
            if last_rc != 0 or stalled:
                reason = f"stalled after {HF_DOWNLOAD_RETRIES} attempts" if stalled else f"exit={last_rc}"
                raise SystemExit(f"[boot_g4] FATAL: audio model download failed for {mid} ({hf_repo}): {reason}")
        finally:
            _cleanup_hf_caches(target_dir, local_only=True)

        ready_marker.write_text(f"{hf_repo}\n", encoding="utf-8")
        log(f"[boot_g4] audio model {mid} staged in {time.time() - t0:.1f}s at {target_dir}")
    return AUDIO_MODELS_DIR


def write_audio_runner(
    work_dir: Path,
    log_dir: Path,
    audio_script: Path,
    key_path: Path,
    asr_python: str,
    tts_python: str,
) -> tuple[Path, bool]:
    cmd = [
        sys.executable,
        "-u",
        str(audio_script),
        "--host", "127.0.0.1",
        "--port", str(AUDIO_PORT),
        "--models-dir", str(AUDIO_MODELS_DIR),
        "--packs", AUDIO_PACKS,
        "--residency", AUDIO_RESIDENCY,
        "--asr-python", asr_python,
        "--tts-python", tts_python,
        "--idle-unload-sec", str(0 if AUDIO_RESIDENCY == "resident" else AUDIO_IDLE_UNLOAD_SEC),
        "--min-free-vram-mib", str(AUDIO_MIN_FREE_VRAM_MIB),
    ]
    script_hash = ""
    if audio_script.is_file():
        import hashlib
        script_hash = hashlib.sha256(audio_script.read_bytes()).hexdigest()[:16]
    env_lines: tuple[str, ...] = (f"# audio_sha256={script_hash}",) if script_hash else ()
    env_lines += (f'export BASALT_KEY="$(cat {shlex.quote(str(key_path))})"',)
    return _write_timestamped_runner(
        work_dir / "run_audio_server.sh",
        work_dir,
        cmd,
        log_dir / "audio_server.log",
        env_lines=env_lines,
    )


def stage_comfyui_models(comfy_dir: Path, *, allow_skip_if_present: bool = False) -> list[Path]:
    """Download selected ComfyUI model packs serially, clearing HF cache after every file to prevent disk spikes."""
    staged: list[Path] = []
    models_root = comfy_dir / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    force = os.environ.get("MODEL_FORCE_REDOWNLOAD", "0") == "1"
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    for repo, hf_path, target_path, approx_bytes in _iter_comfyui_pack_files(comfy_dir):
        min_skip = max(10 << 20, int(approx_bytes * 0.9))
        target_path.parent.mkdir(parents=True, exist_ok=True)
        # Check canonical target_path first so already-moved split_files/Illustrious weights skip in 0s on retries & hot restarts.
        if (not force) and target_path.is_file():
            local_sz = target_path.stat().st_size
            if allow_skip_if_present and local_sz >= min_skip:
                log(
                    f"[boot_g4] ComfyUI model already staged "
                    f"({local_sz / (1 << 30):.2f} GiB): {target_path.name}"
                )
                staged.append(target_path)
                continue
            exp_sz = _hf_expected_size(repo, hf_path, token=hf_token)
            if (exp_sz is not None and local_sz == exp_sz) or (exp_sz is None and local_sz >= min_skip):
                log(
                    f"[boot_g4] ComfyUI model already staged "
                    f"({local_sz / (1 << 30):.2f} GiB, verified): {target_path.name}"
                )
                staged.append(target_path)
                continue
        dst = _download_from_hf(
            repo,
            hf_path,
            min_skip_bytes=min_skip,
            allow_skip_if_present=allow_skip_if_present,
            case_insensitive_fallback=False,
            dest_dir=models_root,
            clear_cache_after=True,
        )
        if dst.resolve() != target_path.resolve():
            src_parent = dst.parent
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(target_path))
            dst = target_path
            cur_dir = src_parent
            models_root_res = models_root.resolve()
            while cur_dir.is_dir():
                try:
                    cur_res = cur_dir.resolve()
                except OSError:
                    break
                if cur_res == models_root_res or models_root_res not in cur_res.parents:
                    break
                if any(cur_dir.iterdir()):
                    break
                try:
                    cur_dir.rmdir()
                except OSError:
                    break
                cur_dir = cur_dir.parent
        staged.append(dst)
    # Remove empty intermediate HF subdirectories (e.g. models/split_files, models/Illustrious) after moves.
    for sub in ("split_files", "Illustrious"):
        sub_dir = models_root / sub
        if sub_dir.is_dir():
            for root_p, _dirs, files in os.walk(sub_dir, topdown=False):
                rp = Path(root_p)
                if not files and not any(rp.iterdir()):
                    rp.rmdir()
    _cleanup_hf_caches(models_root, local_only=True)
    return staged


def stage_model_drive() -> Path:
    if not DRIVE_ROOT.is_dir():
        raise SystemExit(f"[boot_g4] Drive not mounted at {DRIVE_ROOT}")
    src = locate_drive_file(MODEL_NAME, required=True)
    assert src is not None
    WORK.mkdir(parents=True, exist_ok=True)
    dst = WORK / MODEL_NAME
    src_size = src.stat().st_size
    if dst.is_file() and dst.stat().st_size == src_size:
        log(f"[boot_g4] Drive model already staged ({src_size / (1024**3):.2f} GiB), skipping copy")
        return dst

    tmp = WORK / f".{MODEL_NAME}.tmp"
    log(f"[boot_g4] copying Drive model ({src_size / (1024**3):.2f} GiB) with 16MiB buffer...")
    t0 = time.time()
    copied = 0
    next_pct = 25
    chunk_size = 16 * 1024 * 1024
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            buf = fi.read(chunk_size)
            if not buf:
                break
            fo.write(buf)
            copied += len(buf)
            if src_size > 0:
                pct = int((copied * 100) / src_size)
                while pct >= next_pct and next_pct <= 100:
                    log(
                        f"[boot_g4] model copy progress: {next_pct}% "
                        f"({copied / (1024**3):.2f}/{src_size / (1024**3):.2f} GiB)"
                    )
                    next_pct += 25
        fo.flush()
        os.fsync(fo.fileno())
    os.replace(tmp, dst)
    dt = max(time.time() - t0, 1e-6)
    log(f"[boot_g4] model copy done in {dt:.1f}s ({(src_size / (1024 * 1024)) / dt:.1f} MiB/s)")
    return dst


def stage_model(allow_skip_if_present: bool = False) -> Path:
    dst = WORK / MODEL_NAME
    force = os.environ.get("MODEL_FORCE_REDOWNLOAD", "0") == "1"
    if (
        allow_skip_if_present
        and not force
        and dst.is_file()
        and dst.stat().st_size >= _min_valid_basalt_bytes(MODEL_NAME)
        and not _has_incomplete_marker_for(WORK, dst)
    ):
        log(f"[boot_g4] reusing already staged model for fast restart: {dst}")
        return dst

    if MODEL_SOURCE == "drive":
        return stage_model_drive()
    if MODEL_SOURCE == "auto":
        try:
            return download_model_hf()
        except Exception as exc:  # noqa: BLE001
            if DRIVE_ROOT.is_dir():
                log(f"[boot_g4] WARNING: HF download failed ({exc}); falling back to Drive")
                return stage_model_drive()
            raise
    if MODEL_SOURCE == "hf":
        return download_model_hf()
    raise SystemExit(
        f"[boot_g4] FATAL: invalid MODEL_SOURCE={MODEL_SOURCE!r} (expected 'hf', 'drive', or 'auto')"
    )


def ensure_cloudflared() -> Path:
    cf_dst = WORK / "cloudflared"
    if cf_dst.is_file() and os.access(cf_dst, os.X_OK):
        return cf_dst
    src = locate_drive_file(CF_BIN_NAME, required=False)
    if src is not None:
        shutil.copy2(src, cf_dst)
        cf_dst.chmod(0o755)
        log(f"[boot_g4] cloudflared copied -> {cf_dst}")
        return cf_dst
    sys_cf = shutil.which("cloudflared")
    if sys_cf:
        shutil.copy2(sys_cf, cf_dst)
        cf_dst.chmod(0o755)
        return cf_dst
    log(f"[boot_g4] downloading static cloudflared from {CF_RELEASE_URL}")
    tmp = WORK / ".cloudflared.tmp"
    req = urllib.request.Request(CF_RELEASE_URL, headers={"User-Agent": "colab-g4-basalt/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o755)
        with os.fdopen(fd, "wb") as fo:
            shutil.copyfileobj(resp, fo, length=1024 * 1024)
            fo.flush()
            os.fsync(fo.fileno())
    header = tmp.read_bytes()[:4]
    if header != b"\x7fELF" or tmp.stat().st_size < (1 << 20):
        tmp.unlink(missing_ok=True)
        raise SystemExit("[boot_g4] FATAL: downloaded cloudflared binary failed ELF/size sanity check")
    os.replace(tmp, cf_dst)
    cf_dst.chmod(0o755)
    return cf_dst


def _stage_secret_file(filename: str, required: bool = True) -> Optional[Path]:
    candidates = [
        WORK / filename,
        DEPLOY_DIR / filename,
        Path("/content") / filename,
    ]
    for p in candidates:
        if p.is_file() and p.stat().st_size > 0:
            p.chmod(0o600)
            work_dst = WORK / filename
            if p.resolve() != work_dst.resolve():
                shutil.copy2(p, work_dst)
                work_dst.chmod(0o600)
            return work_dst
    if required:
        raise SystemExit(
            f"[boot_g4] FATAL: MISSING {filename} (checked {WORK}, {DEPLOY_DIR}, /content)"
        )
    return None


def find_token() -> Path:
    res = _stage_secret_file("cf-tunnel.token", required=True)
    assert res is not None
    return res


def ensure_ssh_client() -> Path:
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        _ensure_apt_packages(["openssh-client"])
        ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        raise SystemExit("[boot_g4] FATAL: ssh client unavailable")
    return Path(ssh_bin)


def find_ssh_key() -> Path:
    res = _stage_secret_file("ssh-tunnel.key", required=True)
    assert res is not None
    return res


def find_ssh_known_hosts() -> Optional[Path]:
    return _stage_secret_file("ssh-tunnel.known_hosts", required=False)


def write_comfy_key_file(work_dir: Path) -> Optional[Path]:
    """Write optional dedicated COMFYUI_KEY to 0600 file; return None when reusing BASALT_KEY."""
    comfy_key = os.environ.get("COMFYUI_KEY", "").strip()
    key_path = work_dir / ".comfy_key"
    if not comfy_key:
        key_path.unlink(missing_ok=True)
        return None
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as kf:
        kf.write(comfy_key + "\n")
    key_path.chmod(0o600)
    return key_path


def write_config_and_key(
    work_dir: Path, dry_run: bool = False, tunnel_mode: str = "cf"
) -> tuple[Path, Path]:
    key = os.environ.get("BASALT_KEY", "").strip()
    if not key:
        if dry_run:
            key = "dry-run-placeholder-key"
        else:
            raise SystemExit("[boot_g4] FATAL: BASALT_KEY env missing")

    key_path = work_dir / ".api_key"
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as kf:
        kf.write(key + "\n")
    key_path.chmod(0o600)

    allowed_raw = os.environ.get("ALLOWED_HOSTS", "").strip()
    engine_cfg: dict[str, object] = {}
    if MODEL_ARCH == "qwen4exp":
        engine_cfg["resident-experts"] = True
        engine_cfg["ple-io"] = "ram"
    if BASALT_VRAM_RESERVE_MIB > 0:
        engine_cfg["vram-reserve-mib"] = BASALT_VRAM_RESERVE_MIB
    if BASALT_RAM_RESERVE_MIB > 0:
        engine_cfg["ram-reserve-mib"] = BASALT_RAM_RESERVE_MIB
    if BASALT_CONVERSATION_CACHE_MIN_FREE_MIB > 0:
        engine_cfg["conversation-cache-min-free-mib"] = BASALT_CONVERSATION_CACHE_MIN_FREE_MIB

    cfg = {
        "version": 2,
        "models": [
            {
                "model": str(work_dir / MODEL_NAME),
                "alias": MODEL_ALIAS,
                "gpu": "0",
                "max-context": MAX_CONTEXT,
                "kv": KV_DTYPE,
                "fit-max-tokens": True,
                "vision": _vision_json_value(VISION_MODE),
            }
        ],
        "engine": engine_cfg,
        "server": {
            "host": "127.0.0.1",
            "port": basalt_listen_port(),
            "allowed-host": parse_allowed_hosts(allowed_raw, tunnel_mode=tunnel_mode),
        },
    }
    cfg_path = work_dir / "basalt_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    log(f"[boot_g4] wrote {cfg_path} (API key NOT in JSON; allowed-host={cfg['server']['allowed-host']})")
    return cfg_path, key_path


def _effective_basalt_defaults() -> dict[str, str]:
    """Resolve Basalt runtime flag defaults (Plan A/B co-residency, model arch, and single-slot boost)."""
    if COMFYUI_WAN_720:
        def_ckpt_pool = "12288"
        def_conv_cache = "12288"
        def_conv_slots = "8"
    elif COMFYUI_HEAVY_VIDEO:
        def_ckpt_pool = "12288"
        def_conv_cache = "16384"
        def_conv_slots = "12"
    elif COMFYUI_ENABLED:
        def_ckpt_pool = "16384"
        def_conv_cache = "24576"
        def_conv_slots = "16"
    else:
        def_ckpt_pool = "32768"
        def_conv_cache = "65536"
        def_conv_slots = "32"
    raw_conv_cache = os.environ.get("BASALT_CONVERSATION_CACHE_MIB")
    if raw_conv_cache is None or not raw_conv_cache.strip():
        raw_conv_cache = os.environ.get("BASALT_CONV_CACHE_MIB")
    conv_cache_mib = (
        raw_conv_cache.strip()
        if (raw_conv_cache is not None and raw_conv_cache.strip())
        else def_conv_cache
    )
    max_running_int = resolve_effective_max_running(warn=False)
    max_running_str = str(max_running_int)
    # `--drafter` is registered only for `qwen4exp` in Basalt data/flags.toml; museglimmer auto-uses its bundled DFlash 2 via `--spec`.
    drafter_val = os.environ.get("BASALT_DRAFTER", "dflash2") if MODEL_ARCH == "qwen4exp" else ""
    spec_val = resolve_effective_spec(MODEL_ARCH, max_running=max_running_int, raw_spec=BASALT_SPEC_RAW)
    return {
        "max_running": max_running_str,
        "drafter": drafter_val,
        "spec": spec_val,
        "answer_room": os.environ.get("BASALT_ANSWER_ROOM", "0"),
        "more_samplers": os.environ.get("BASALT_MORE_SAMPLERS", "on"),
        "prompt_cache": os.environ.get("BASALT_PROMPT_CACHE", "32"),
        "checkpoint_pool_mib": os.environ.get("BASALT_CHECKPOINT_POOL_MIB", def_ckpt_pool),
        "prompt_cache_root": os.environ.get("BASALT_PROMPT_CACHE_ROOT", "2048"),
        "prompt_cache_every": os.environ.get("BASALT_PROMPT_CACHE_EVERY", "2048"),
        "conversation_cache_mib": conv_cache_mib,
        "conversation_cache_slots": os.environ.get("BASALT_CONVERSATION_CACHE_SLOTS", def_conv_slots),
        "conversation_cache_eviction": os.environ.get("BASALT_CONVERSATION_CACHE_EVICTION", "value"),
        "vram_reserve_mib": str(BASALT_VRAM_RESERVE_MIB) if BASALT_VRAM_RESERVE_MIB > 0 else "",
        "ram_reserve_mib": str(BASALT_RAM_RESERVE_MIB) if BASALT_RAM_RESERVE_MIB > 0 else "",
        "conversation_cache_min_free_mib": (
            str(BASALT_CONVERSATION_CACHE_MIN_FREE_MIB)
            if BASALT_CONVERSATION_CACHE_MIN_FREE_MIB > 0
            else ""
        ),
        "kv_pool": BASALT_KV_POOL,
    }


def discover_basalt_cmd(
    basalt_bin: Path,
    python_bin: str,
    cfg_path: Path,
    key_path: Path,
    *,
    dry_run: bool = False,
) -> list[str]:
    help_txt = ""
    if dry_run:
        help_txt = (
            "--python --api-key-file --max-running --drafter --spec --answer-room "
            "--more-samplers --prompt-cache --checkpoint-pool-mib "
            "--prompt-cache-root --prompt-cache-every --conversation-cache-mib "
            "--conversation-cache-slots --conversation-cache-eviction "
            "--conversation-cache-min-free-mib --vram-reserve-mib --ram-reserve-mib "
            "--kv-pool on|full|N --request-lines --vision"
        )
    else:
        chunks: list[str] = []
        probe_cmds = [
            [str(basalt_bin), "serve", "--python", python_bin, "--help"]
            if python_bin
            else [str(basalt_bin), "serve", "--help"],
            [str(basalt_bin), "--help"],
            [str(basalt_bin), "--list-flags"],
        ]
        for pcmd in probe_cmds:
            try:
                out = subprocess.check_output(
                    pcmd,
                    text=True,
                    stderr=subprocess.STDOUT,
                    timeout=30,
                )
                chunks.append(out)
            except Exception as exc:  # noqa: BLE001
                log(f"[boot_g4] probe {' '.join(pcmd[1:])} note: {exc}")
        help_txt = "\n".join(chunks)

    cmd = [str(basalt_bin), "serve", "--config", str(cfg_path)]
    if "--python" in help_txt and python_bin:
        cmd += ["--python", python_bin]

    if "--api-key-file" in help_txt or not help_txt:
        cmd += ["--api-key-file", str(key_path)]
    elif "--api-key" in help_txt:
        cmd += ["--api-key", key_path.read_text(encoding="utf-8").strip()]

    eff = _effective_basalt_defaults()
    flag_values = [
        ("--max-running", eff["max_running"]),
        ("--drafter", eff["drafter"]),
        ("--spec", eff["spec"]),
        ("--answer-room", eff["answer_room"]),
        ("--more-samplers", eff["more_samplers"]),
        ("--prompt-cache", eff["prompt_cache"]),
        ("--checkpoint-pool-mib", eff["checkpoint_pool_mib"]),
        ("--prompt-cache-root", eff["prompt_cache_root"]),
        ("--prompt-cache-every", eff["prompt_cache_every"]),
        ("--conversation-cache-mib", eff["conversation_cache_mib"]),
        ("--conversation-cache-slots", eff["conversation_cache_slots"]),
        ("--conversation-cache-eviction", eff["conversation_cache_eviction"]),
        ("--vram-reserve-mib", eff["vram_reserve_mib"]),
        ("--ram-reserve-mib", eff["ram_reserve_mib"]),
        ("--conversation-cache-min-free-mib", eff["conversation_cache_min_free_mib"]),
        ("--vision", VISION_MODE),
    ]
    for flag, val in flag_values:
        if not val:
            continue
        if flag in help_txt:
            cmd += [flag, val]
        elif flag == "--max-running" and "--max-concurrent" in help_txt:
            cmd += ["--max-concurrent", val]
        elif flag == "--vision" and not help_txt:
            cmd += [flag, val]

    kv_pool_val = eff.get("kv_pool", "on")
    if kv_pool_val and kv_pool_val != "on":
        if _basalt_help_supports_kv_pool_floor(help_txt):
            cmd += ["--kv-pool", kv_pool_val]
        else:
            log(
                f"[boot_g4] WARNING: staged basalt binary does not support `--kv-pool on|full|N`; "
                f"skipping --kv-pool {kv_pool_val} (rebuild Basalt >= {BASALT_MIN_COMMIT} for ComfyUI co-residency KV floor)"
            )

    if os.environ.get("BASALT_REQUEST_LINES", "1") == "1" and "--request-lines" in help_txt:
        cmd += ["--request-lines"]

    extra_raw = os.environ.get("BASALT_EXTRA_ARGS", "").strip()
    if extra_raw:
        cmd += shlex.split(extra_raw)

    # Guardrail: never emit --image-remote-only by default.
    if "--image-remote-only" in cmd and "--image-remote-only" not in shlex.split(extra_raw or ""):
        cmd = [c for c in cmd if c != "--image-remote-only"]

    masked_cmd: list[str] = []
    hide_next = False
    for tok in cmd:
        if hide_next:
            masked_cmd.append("<redacted>")
            hide_next = False
            continue
        masked_cmd.append(tok)
        if tok == "--api-key":
            hide_next = True
    log(f"[boot_g4] basalt cmd: {' '.join(masked_cmd)}")
    return cmd


def discover_llama_cmd(
    llama_bin: Path,
    model_path: Path,
    alias: str,
    port: int,
    key_path: Path,
    mode: str,
    *,
    dry_run: bool = False,
) -> list[str]:
    """Build llama-server command line for 'embed' or 'rerank' mode."""
    help_txt = ""
    if dry_run:
        help_txt = (
            "--api-key-file --alias --embedding --reranking --pooling "
            "--flash-attn [on|off|auto] --parallel -ngl -c -b -ub --host --port"
        )
    else:
        try:
            help_txt = subprocess.check_output(
                [str(llama_bin), "--help"],
                text=True,
                stderr=subprocess.STDOUT,
                timeout=20,
            )
        except Exception as exc:  # noqa: BLE001
            log(f"[boot_g4] llama-server --help probe note: {exc}")

    cmd = [
        str(llama_bin),
        "-m", str(model_path),
        "--alias", alias,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "999",
        "-c", str(LLAMA_CTX_SIZE),
        "-b", str(LLAMA_BATCH_SIZE),
        "-ub", str(LLAMA_UBATCH_SIZE),
        "--parallel", str(LLAMA_PARALLEL),
    ]
    if mode == "embed":
        cmd += ["--embedding", "--pooling", "last"]
    elif mode == "rerank":
        cmd += ["--reranking", "--pooling", "rank", "--embedding"]
    else:
        raise SystemExit(f"[boot_g4] FATAL: invalid llama mode={mode!r}")

    if "--api-key-file" in help_txt or not help_txt:
        cmd += ["--api-key-file", str(key_path)]
    elif "--api-key" in help_txt:
        cmd += ["--api-key", key_path.read_text(encoding="utf-8").strip()]

    if re.search(r"--flash-attn\s+(?:\[?on|<|\{on)", help_txt):
        cmd += ["--flash-attn", "on"]

    masked: list[str] = []
    hide_next = False
    for tok in cmd:
        if hide_next:
            masked.append("<redacted>")
            hide_next = False
            continue
        masked.append(tok)
        if tok == "--api-key":
            hide_next = True
    log(f"[boot_g4] llama-{mode} cmd: {' '.join(masked)}")
    return cmd


def _write_if_changed(path: Path, content: str, mode: int = 0o755) -> bool:
    changed = True
    if path.is_file():
        try:
            changed = path.read_text(encoding="utf-8") != content
        except OSError:
            changed = True
    if changed:
        path.write_text(content, encoding="utf-8")
    path.chmod(mode)
    return changed


def _write_timestamped_runner(
    runner_path: Path,
    workdir: Optional[Path],
    cmd: list[str],
    log_file: Path,
    *,
    env_lines: tuple[str, ...] = (),
    mode: int = 0o700,
    flush_cr: bool = False,
    log_max_bytes: int = 10 * 1024 * 1024,
) -> tuple[Path, bool]:
    quoted_cmd = " ".join(shlex.quote(c) for c in cmd)
    log_path = shlex.quote(str(log_file))
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "export PYTHONUNBUFFERED=1",
        f"LOG_MAX_BYTES=\"${{LOG_MAX_BYTES:-{max(1024, int(log_max_bytes))}}}\"",
        *env_lines,
    ]
    if workdir is not None:
        lines.append(f"cd {shlex.quote(str(workdir))}")
    rot_body = (
        f"_lf={log_path}; _ln=0; _max=\"${{LOG_MAX_BYTES:-{max(1024, int(log_max_bytes))}}}\"; "
        "exec 3>> \"$_lf\"; "
        "_rot(){ _ln=$((_ln + 1)); if (( _ln >= 200 )); then _ln=0; "
        "_sz=$(stat -c%s \"$_lf\" 2>/dev/null || stat -f%z \"$_lf\" 2>/dev/null || echo 0); "
        "if (( _sz >= _max )); then exec 3>&-; mv -f \"$_lf\" \"${_lf}.1\" 2>/dev/null || : > \"$_lf\"; exec 3>> \"$_lf\"; fi; fi; }; "
    )
    if flush_cr:
        # ComfyUI tqdm progress bars emit leading '\r' without '\n' until a full pass finishes.
        # Convert '\r' -> '\n' unbuffered, throttle progress updates to <=1 line/sec, flush partial lines
        # after 2s idle, and rotate the log file at LOG_MAX_BYTES (keeping 1 backup .1).
        cr_logger = (
            f"set +e +o pipefail; {rot_body} _last_cr=-1; "
            "stdbuf -i0 -o0 tr '\\r' '\\n' | while true; do "
            "if IFS= read -r -t 2 line; then "
            "if [[ -n \"$line\" ]]; then "
            "if [[ (\"$line\" == *'%|'* || \"$line\" == *'it/s'* || \"$line\" == *'s/it'*) && \"$line\" != *'100%'* ]]; then "
            "(( SECONDS - _last_cr < 1 )) && continue; _last_cr=$SECONDS; fi; "
            "TZ=UTC printf '%(%Y-%m-%dT%H:%M:%SZ)T %s\\n' -1 \"$line\" >&3; _rot; fi; "
            "else rc=$?; "
            "if [[ -n \"$line\" ]]; then TZ=UTC printf '%(%Y-%m-%dT%H:%M:%SZ)T %s\\n' -1 \"$line\" >&3; _rot; fi; "
            "(( rc == 142 )) && continue; break; fi; done"
        )
        fallback_logger = (
            f"set +e; {rot_body} "
            "while IFS= read -r line || [[ -n \"$line\" ]]; do "
            "TZ=UTC printf '%(%Y-%m-%dT%H:%M:%SZ)T %s\\n' -1 \"$line\" >&3; _rot; done"
        )
        lines += [
            "if (( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 2) )); then",
            "  if command -v stdbuf >/dev/null 2>&1; then",
            f"    exec > >({cr_logger}) 2>&1",
            "  else",
            f"    exec > >({fallback_logger}) 2>&1",
            "  fi",
            f"  exec {quoted_cmd}",
            "fi",
            f"exec {quoted_cmd} >> {log_path} 2>&1",
        ]
    else:
        std_logger = (
            f"set +e; {rot_body} "
            "while IFS= read -r line || [[ -n \"$line\" ]]; do "
            "TZ=UTC printf '%(%Y-%m-%dT%H:%M:%SZ)T %s\\n' -1 \"$line\" >&3; _rot; done"
        )
        lines += [
            "if (( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 2) )); then",
            f"  exec > >({std_logger}) 2>&1",
            f"  exec {quoted_cmd}",
            "fi",
            f"exec {quoted_cmd} >> {log_path} 2>&1",
        ]
    changed = _write_if_changed(runner_path, "\n".join(lines) + "\n", mode=mode)
    return runner_path, changed


def _build_ld_library_path_line(extra_front: tuple[str, ...] = ()) -> Optional[str]:
    cuda_dirs = _collect_cuda_lib_dirs()
    front = [p for p in extra_front if p]
    if not front and not cuda_dirs:
        return None
    parts: list[str] = []
    for p in front:
        parts.append(shlex.quote(p))
    if front:
        parts.append('"${LD_LIBRARY_PATH:-}"')
    else:
        parts.append('"${LD_LIBRARY_PATH:-}"')
    for p in cuda_dirs:
        parts.append(shlex.quote(p))
    joined = ":".join(parts)
    # Strip empty leading/trailing/duplicate colons cleanly at runtime.
    return f'_ldp={joined}; _ldp="${{_ldp#:}}"; _ldp="${{_ldp%:}}"; export LD_LIBRARY_PATH="${{_ldp//::/:}}"'


def write_basalt_runner(
    work_dir: Path,
    log_dir: Path,
    pkg_root: Path,
    basalt_cmd: list[str],
) -> Path:
    ld_line = _build_ld_library_path_line()
    env_lines = (ld_line,) if ld_line else ()
    runner, _ = _write_timestamped_runner(
        work_dir / "run_basalt.sh",
        pkg_root,
        basalt_cmd,
        log_dir / "basalt_server.log",
        env_lines=env_lines,
        mode=0o700,
    )
    return runner


def write_llama_runner(
    work_dir: Path,
    log_dir: Path,
    llama_pkg_bin: Path,
    role: str,
    llama_cmd: list[str],
) -> tuple[Path, bool]:
    ld_line = _build_ld_library_path_line((str(llama_pkg_bin),))
    assert ld_line is not None
    return _write_timestamped_runner(
        work_dir / f"run_llama_{role}.sh",
        work_dir,
        llama_cmd,
        log_dir / f"llama_{role}.log",
        env_lines=(ld_line,),
        mode=0o700,
    )


def write_instance_meta(
    work_dir: Path,
    *,
    comfy_dir: Path = COMFYUI_DIR,
    embed_model_path: Optional[Path] = None,
    rerank_model_path: Optional[Path] = None,
    rag_enabled: bool = LLAMA_RAG_ENABLED,
    comfy_enabled: bool = COMFYUI_ENABLED,
) -> Path:
    """Write non-secret effective runtime metadata for rag_gateway.py `/v1/models` auto-enrichment."""
    eff = _effective_basalt_defaults()

    embed_file = embed_model_path.name if embed_model_path is not None else LLAMA_EMBED_MODEL
    rerank_file = rerank_model_path.name if rerank_model_path is not None else LLAMA_RERANK_MODEL
    active_packs = list(resolve_comfyui_packs(COMFYUI_PACKS)) if comfy_enabled else []
    idle_unload_raw = os.environ.get("COMFYUI_IDLE_UNLOAD_SEC", "300").strip()
    idle_unload_sec = _to_int_or_none(idle_unload_raw)
    if idle_unload_sec is None or idle_unload_sec < 0:
        idle_unload_sec = 300
    try:
        reserve_vram_gib = float(COMFYUI_RESERVE_VRAM)
    except ValueError:
        reserve_vram_gib = 0.0

    meta: dict[str, object] = {
        "schema_version": 1,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "basalt": {
            "alias": MODEL_ALIAS,
            "model_arch": MODEL_ARCH,
            "build_source": _BASALT_BUILD_SOURCE,
            "model_source": MODEL_SOURCE,
            "hf_repo": MODEL_HF_REPO if MODEL_SOURCE != "drive" else "",
            "weight_file": MODEL_NAME,
            "model_path": str(work_dir / MODEL_NAME),
            "max_context": MAX_CONTEXT,
            "kv_dtype": KV_DTYPE,
            "vision_mode": VISION_MODE,
            "drafter": eff["drafter"] or ("dflash2" if MODEL_ARCH == "museglimmer" else ""),
            "spec": _to_int_or_none(eff["spec"]),
            "single_slot_boost": bool(BASALT_SINGLE_SLOT_BOOST),
            "max_running": _to_int_or_none(eff["max_running"]),
            "fit_max_tokens": True,
            "resident_experts": MODEL_ARCH == "qwen4exp",
            "ple_io": "ram" if MODEL_ARCH == "qwen4exp" else "",
            "answer_room": _to_int_or_none(eff["answer_room"]),
            "more_samplers": eff["more_samplers"].strip().lower() not in ("0", "false", "no", "off"),
            "prompt_cache": _to_int_or_none(eff["prompt_cache"]),
            "prompt_cache_root": _to_int_or_none(eff["prompt_cache_root"]),
            "prompt_cache_every": _to_int_or_none(eff["prompt_cache_every"]),
            "checkpoint_pool_mib": _to_int_or_none(eff["checkpoint_pool_mib"]),
            "conversation_cache_mib": _to_int_or_none(eff["conversation_cache_mib"]),
            "conversation_cache_slots": _to_int_or_none(eff["conversation_cache_slots"]),
            "conversation_cache_eviction": eff["conversation_cache_eviction"],
            "conversation_cache_min_free_mib": _to_int_or_none(eff["conversation_cache_min_free_mib"]),
            "vram_reserve_mib": BASALT_VRAM_RESERVE_MIB,
            "ram_reserve_mib": BASALT_RAM_RESERVE_MIB,
            "kv_pool": eff["kv_pool"],
        },
        "rag": {
            "enabled": bool(rag_enabled),
            "profile": "compact" if LLAMA_RAG_COMPACT else "full",
            "ctx_size": LLAMA_CTX_SIZE,
            "batch_size": LLAMA_BATCH_SIZE,
            "ubatch_size": LLAMA_UBATCH_SIZE,
            "parallel": LLAMA_PARALLEL,
            "embed": {
                "alias": LLAMA_EMBED_ALIAS,
                "hf_repo": LLAMA_EMBED_HF_REPO,
                "weight_file": embed_file,
                "pooling": "last",
            },
            "rerank": {
                "alias": LLAMA_RERANK_ALIAS,
                "hf_repo": LLAMA_RERANK_HF_REPO,
                "weight_file": rerank_file,
                "pooling": "rank",
            },
        },
        "comfyui": {
            "enabled": bool(comfy_enabled),
            "packs": COMFYUI_PACKS if comfy_enabled else "none",
            "active_packs": active_packs,
            "reserve_vram_gib": reserve_vram_gib,
            "idle_unload_sec": idle_unload_sec,
            "models_dir": str(comfy_dir / "models"),
        },
        "audio": {
            "enabled": bool(AUDIO_ENABLED),
            "packs": AUDIO_PACKS if AUDIO_ENABLED else "none",
            "residency": AUDIO_RESIDENCY if AUDIO_ENABLED else "ondemand",
            "residency_desired": _AUDIO_RESIDENCY_DESIRED if AUDIO_ENABLED else "ondemand",
            "models": resolve_audio_packs(AUDIO_PACKS) if AUDIO_ENABLED else [],
            "port": AUDIO_PORT if AUDIO_ENABLED else 0,
            "idle_unload_sec": 0 if AUDIO_RESIDENCY == "resident" else AUDIO_IDLE_UNLOAD_SEC,
            "min_free_vram_mib": AUDIO_MIN_FREE_VRAM_MIB,
        },
    }
    dst = work_dir / "instance_meta.json"
    tmp = work_dir / ".instance_meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.chmod(0o644)
    os.replace(tmp, dst)
    log(f"[boot_g4] wrote {dst} (non-secret instance metadata for /v1/models)")
    return dst


def write_gateway_runner(
    work_dir: Path,
    log_dir: Path,
    python_bin: str,
    gateway_script: Path,
    key_path: Path,
    allowed_hosts: list[str],
    *,
    rag_enabled: bool = LLAMA_RAG_ENABLED,
    comfy_enabled: bool = COMFYUI_ENABLED,
    audio_enabled: bool = AUDIO_ENABLED,
    comfy_key_path: Optional[Path] = None,
    instance_meta_path: Optional[Path] = None,
) -> tuple[Path, bool]:
    basalt_port = basalt_listen_port(rag_enabled, comfy_enabled, audio_enabled=audio_enabled)
    cmd = [
        python_bin,
        "-u",
        str(gateway_script),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--basalt-url", f"http://127.0.0.1:{basalt_port}",
        "--embed-url", f"http://127.0.0.1:{LLAMA_EMBED_PORT}",
        "--rerank-url", f"http://127.0.0.1:{LLAMA_RERANK_PORT}",
        "--embed-alias", LLAMA_EMBED_ALIAS,
        "--rerank-alias", LLAMA_RERANK_ALIAS,
        "--api-key-file", str(key_path),
        "--allowed-hosts", ",".join(allowed_hosts),
    ]
    if instance_meta_path is not None:
        cmd += ["--instance-meta-file", str(instance_meta_path)]
    if not rag_enabled:
        cmd.append("--disable-rag")
    if comfy_enabled:
        cmd += [
            "--comfy-url", f"http://127.0.0.1:{COMFYUI_PORT}",
            "--comfy-packs", COMFYUI_PACKS,
        ]
        if comfy_key_path is not None:
            cmd += ["--comfy-key-file", str(comfy_key_path)]
    if audio_enabled:
        cmd += [
            "--audio-url", f"http://127.0.0.1:{AUDIO_PORT}",
            "--audio-packs", AUDIO_PACKS,
        ]
    gw_hash = ""
    if gateway_script.is_file():
        import hashlib
        h = hashlib.sha256(gateway_script.read_bytes())
        wf_mod = gateway_script.parent / "comfy_workflows.py"
        if wf_mod.is_file():
            h.update(wf_mod.read_bytes())
        gw_hash = h.hexdigest()[:16]
    env_lines = (f"# gateway_sha256={gw_hash}",) if gw_hash else ()
    if comfy_enabled:
        # Include timeouts and ComfyUI input dir in runner change detection and detached launches.
        timeout_raw = os.environ.get("COMFYUI_VIDEO_TIMEOUT_SEC", "3600")
        env_lines += (f"export COMFYUI_VIDEO_TIMEOUT_SEC={shlex.quote(timeout_raw)}",)
        idle_raw = os.environ.get("COMFYUI_IDLE_UNLOAD_SEC", "").strip()
        if idle_raw:
            env_lines += (f"export COMFYUI_IDLE_UNLOAD_SEC={shlex.quote(idle_raw)}",)
        comfy_input_dir = str((Path(os.environ["COMFYUI_DIR"]) if os.environ.get("COMFYUI_DIR", "").strip() else (WORK / "ComfyUI")) / "input")
        env_lines += (f"export COMFYUI_INPUT_DIR={shlex.quote(comfy_input_dir)}",)
    return _write_timestamped_runner(
        work_dir / "run_rag_gateway.sh",
        work_dir,
        cmd,
        log_dir / "rag_gateway.log",
        env_lines=env_lines,
        mode=0o700,
    )


def build_comfyui_cmd(python_bin: str, comfy_dir: Path) -> list[str]:
    """Build ComfyUI server command line with safe co-residency VRAM reserve and no --highvram."""
    cmd = [
        python_bin,
        "-u",
        str(comfy_dir / "main.py"),
        "--listen", "127.0.0.1",
        "--port", str(COMFYUI_PORT),
        "--reserve-vram", str(COMFYUI_RESERVE_VRAM),
    ]
    if COMFYUI_EXTRA_ARGS:
        extra_tokens = shlex.split(COMFYUI_EXTRA_ARGS)
        if not COMFYUI_ALLOW_HIGHVRAM:
            extra_tokens = [tok for tok in extra_tokens if tok not in ("--highvram", "--gpu-only")]
        cmd += extra_tokens
    log(f"[boot_g4] comfyui cmd: {' '.join(cmd)}")
    return cmd


def write_comfyui_runner(
    work_dir: Path,
    log_dir: Path,
    comfy_dir: Path,
    python_bin: str,
) -> tuple[Path, bool]:
    cmd = build_comfyui_cmd(python_bin, comfy_dir)
    env_lines = (
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
    )
    return _write_timestamped_runner(
        work_dir / "run_comfyui.sh",
        comfy_dir,
        cmd,
        log_dir / "comfyui.log",
        env_lines=env_lines,
        mode=0o700,
        flush_cr=True,
    )


def write_cf_tunnel_runner(
    work_dir: Path,
    log_dir: Path,
    cf_bin: Path,
    token_path: Path,
) -> tuple[Path, bool]:
    cf_runner = work_dir / "run_cloudflared.sh"
    cf_log = shlex.quote(str(log_dir / "cloudflared.log"))
    content = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"TUNNEL_TOKEN=\"$(tr -d '\\r\\n' < {shlex.quote(str(token_path))})\"\n"
        "export TUNNEL_TOKEN\n"
        f"printf '[%s] [cf-tunnel] starting\\n' \"$(date -u '+%Y-%m-%dT%H:%M:%SZ')\" >> {cf_log}\n"
        f"exec {shlex.quote(str(cf_bin))} tunnel --no-autoupdate run "
        f">> {cf_log} 2>&1\n"
    )
    changed = _write_if_changed(cf_runner, content, mode=0o755)
    return cf_runner, changed


def write_ssh_tunnel_runner(
    work_dir: Path,
    log_dir: Path,
    ssh_bin: Path,
    key_path: Path,
    known_hosts_path: Optional[Path],
    ssh_cfg: dict[str, object],
) -> tuple[Path, bool]:
    strict_cfg = str(ssh_cfg["strict_host_key"])
    if known_hosts_path is not None:
        strict_val = "accept-new" if strict_cfg == "accept-new" else "yes"
        kh_arg = str(known_hosts_path)
    else:
        if strict_cfg == "yes":
            raise SystemExit(
                "[boot_g4] FATAL: SSH_TUNNEL_STRICT_HOST_KEY=yes requires ssh-tunnel.known_hosts"
            )
        log("[boot_g4] WARNING: ssh-tunnel.known_hosts missing; falling back to StrictHostKeyChecking=accept-new")
        strict_val = "accept-new"
        kh_arg = str(work_dir / ".ssh_known_hosts")

    forward_spec = f"{ssh_cfg['bind_addr']}:{ssh_cfg['remote_port']}:127.0.0.1:{PORT}"
    target_spec = f"{ssh_cfg['user']}@{ssh_cfg['host']}"
    ssh_log = str(log_dir / "ssh_tunnel.log")
    ssh_cmd = [
        str(ssh_bin),
        "-N",
        "-o", "BatchMode=yes",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "IdentitiesOnly=yes",
        "-o", f"ServerAliveInterval={ssh_cfg['server_alive_interval']}",
        "-o", f"ServerAliveCountMax={ssh_cfg['server_alive_count_max']}",
        "-o", f"ConnectTimeout={ssh_cfg['connect_timeout']}",
        "-o", "TCPKeepAlive=yes",
        "-o", f"StrictHostKeyChecking={strict_val}",
        "-o", f"UserKnownHostsFile={kh_arg}",
        "-i", str(key_path),
        "-p", str(ssh_cfg["port"]),
        "-R", forward_spec,
        "--",
        target_spec,
    ]
    quoted_ssh = " ".join(shlex.quote(c) for c in ssh_cmd)
    retry_sleep = int(ssh_cfg["retry_sleep"])
    connect_msg = shlex.quote(f"[ssh-tunnel] connecting {target_spec}:{ssh_cfg['port']} -R {forward_spec}")

    content = (
        "#!/usr/bin/env bash\n"
        "set -u\n"
        f"LOG_FILE={shlex.quote(ssh_log)}\n"
        "CHILD_PID=\"\"\n"
        "cleanup_ssh() {\n"
        "  if [[ -n \"$CHILD_PID\" ]]; then\n"
        "    kill -TERM \"$CHILD_PID\" 2>/dev/null || true\n"
        "    for _ in 1 2 3 4; do\n"
        "      kill -0 \"$CHILD_PID\" 2>/dev/null || break\n"
        "      sleep 0.5\n"
        "    done\n"
        "    kill -KILL \"$CHILD_PID\" 2>/dev/null || true\n"
        "  fi\n"
        "  exit 0\n"
        "}\n"
        "trap cleanup_ssh INT TERM HUP\n"
        "while true; do\n"
        f"  printf '[%s] %s\\n' \"$(date -u '+%Y-%m-%dT%H:%M:%SZ')\" {connect_msg} >> \"$LOG_FILE\"\n"
        f"  {quoted_ssh} >> \"$LOG_FILE\" 2>&1 &\n"
        "  CHILD_PID=$!\n"
        "  wait \"$CHILD_PID\"\n"
        "  rc=$?\n"
        "  CHILD_PID=\"\"\n"
        f"  printf '[%s] [ssh-tunnel] disconnected rc=%s; reconnecting in {retry_sleep}s\\n' \"$(date -u '+%Y-%m-%dT%H:%M:%SZ')\" \"$rc\" >> \"$LOG_FILE\"\n"
        f"  sleep {retry_sleep} &\n"
        "  CHILD_PID=$!\n"
        "  wait \"$CHILD_PID\" || true\n"
        "  CHILD_PID=\"\"\n"
        "done\n"
    )
    ssh_runner = work_dir / "run_ssh_tunnel.sh"
    changed = _write_if_changed(ssh_runner, content, mode=0o755)
    return ssh_runner, changed


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _tmux_has(session_name: str) -> bool:
    return (
        subprocess.call(
            ["tmux", "has-session", "-t", session_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        == 0
    )


def _tunnel_session_name(tunnel_mode: str) -> str:
    return "cf-tunnel" if tunnel_mode == "cf" else "ssh-tunnel"


def _tunnel_alive(tunnel_mode: str) -> bool:
    pat = "cloudflared tunnel" if tunnel_mode == "cf" else "ssh-tunnel\\.key"
    return (
        subprocess.call(
            ["pgrep", "-f", pat],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        == 0
    )


def _tunnel_session_healthy(tunnel_mode: str) -> bool:
    sess = _tunnel_session_name(tunnel_mode)
    if not _tmux_has(sess):
        return False
    if tunnel_mode == "cf":
        return _tunnel_alive("cf")
    wrapper_up = (
        subprocess.call(
            ["pgrep", "-f", "run_ssh_tunnel\\.sh"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        == 0
    )
    return wrapper_up and _tunnel_alive("ssh")


def _kill_tunnel_session(tunnel_mode: str) -> bool:
    sess = _tunnel_session_name(tunnel_mode)
    had = False
    if shutil.which("tmux") and _tmux_has(sess):
        log(f"[boot_g4] stopping tmux session {sess}")
        subprocess.run(["tmux", "kill-session", "-t", sess], check=False)
        had = True
    pats = ("cloudflared tunnel",) if tunnel_mode == "cf" else ("run_ssh_tunnel\\.sh", "ssh-tunnel\\.key")
    for pat in pats:
        if subprocess.run(["pkill", "-TERM", "-f", pat], check=False).returncode == 0:
            had = True
    pid_file = LOG_DIR / ("cloudflared.pid" if tunnel_mode == "cf" else "ssh_tunnel.pid")
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            os.kill(pid, 15)
            had = True
        except Exception:  # noqa: BLE001
            pass
        pid_file.unlink(missing_ok=True)
    if had:
        deadline = time.time() + 5
        while _tunnel_alive(tunnel_mode) and time.time() < deadline:
            time.sleep(0.25)
        if _tunnel_alive(tunnel_mode):
            for pat in pats:
                subprocess.run(["pkill", "-KILL", "-f", pat], check=False)
            time.sleep(0.3)
    return had


def _collect_matching_pids(pats: tuple[str, ...]) -> set[int]:
    my_pid = os.getpid()
    found: set[int] = set()
    for pat in pats:
        try:
            proc = subprocess.run(
                ["pgrep", "-f", pat],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except Exception:  # noqa: BLE001
            continue
        for tok in (proc.stdout or "").split():
            if tok.isdigit():
                pid = int(tok)
                if pid > 0 and pid != my_pid:
                    found.add(pid)
    return found


def _wait_gpu_pids_cleared(pids: set[int], timeout_sec: float = 12.0) -> None:
    """Poll nvidia-smi compute apps until none of `pids` still hold GPU/VMM allocations (fail-open if absent)."""
    if not pids or shutil.which("nvidia-smi") is None:
        return
    deadline = time.monotonic() + max(timeout_sec, 0.1)
    while True:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except Exception:  # noqa: BLE001
            return
        if proc.returncode != 0:
            return
        gpu_pids = {
            int(tok.strip())
            for tok in (proc.stdout or "").splitlines()
            if tok.strip().isdigit()
        }
        remaining = pids & gpu_pids
        if not remaining:
            return
        if time.monotonic() >= deadline:
            log(
                f"[boot_g4] WARNING: GPU PIDs {sorted(remaining)} still visible in nvidia-smi "
                f"after {timeout_sec:.1f}s CUDA VMM teardown wait"
            )
            return
        time.sleep(0.3)


def _kill_named_service(session: str, pats: tuple[str, ...], pid_name: str, wait_port: int = 0) -> bool:
    killed_pids = _collect_matching_pids(pats)
    had = bool(killed_pids)
    if shutil.which("tmux") and _tmux_has(session):
        log(f"[boot_g4] stopping tmux session {session}")
        subprocess.run(["tmux", "kill-session", "-t", session], check=False)
        had = True
    for pat in pats:
        if subprocess.run(["pkill", "-TERM", "-f", pat], check=False).returncode == 0:
            had = True
    pid_file = LOG_DIR / pid_name
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            if pid > 0 and pid != os.getpid():
                killed_pids.add(pid)
                os.kill(pid, signal.SIGTERM)
                had = True
        except Exception:  # noqa: BLE001
            pass
        pid_file.unlink(missing_ok=True)
    if had or (wait_port > 0 and _port_open(wait_port)):
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            live_now = _collect_matching_pids(pats)
            killed_pids |= live_now
            port_busy = wait_port > 0 and _port_open(wait_port)
            if not live_now and not port_busy:
                break
            time.sleep(0.3)
        survivors = _collect_matching_pids(pats)
        killed_pids |= survivors
        if survivors:
            for pat in pats:
                subprocess.run(["pkill", "-KILL", "-f", pat], check=False)
            for spid in survivors:
                with contextlib.suppress(OSError):
                    os.kill(spid, signal.SIGKILL)
            kill_deadline = time.monotonic() + 8.0
            while time.monotonic() < kill_deadline:
                live_after = _collect_matching_pids(pats)
                killed_pids |= live_after
                port_busy = wait_port > 0 and _port_open(wait_port)
                if not live_after and not port_busy:
                    break
                time.sleep(0.25)
        _wait_gpu_pids_cleared(killed_pids)
    return had


def _service_healthy(session: str, proc_pat: str, port: int, use_tmux: bool) -> bool:
    if use_tmux and not _tmux_has(session):
        return False
    proc_up = (
        subprocess.call(
            ["pgrep", "-f", proc_pat],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        == 0
    )
    return proc_up and _port_open(port)


def _stop_old_basalt(wait_ports: tuple[int, ...]) -> None:
    basalt_pats = (
        r"serve\.server",
        rf"{re.escape(str(WORK / 'basalt_pkg'))}/bin/basalt(-vision)?\b",
        r"(^|/)basalt(-vision)?([[:space:]]|$)",
    )
    killed_pids = _collect_matching_pids(basalt_pats)
    if shutil.which("tmux") and _tmux_has("basalt-server"):
        log("[boot_g4] stopping existing tmux session basalt-server")
        subprocess.run(["tmux", "kill-session", "-t", "basalt-server"], check=False)
    pid_file = LOG_DIR / "basalt_server.pid"
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            if pid > 0 and pid != os.getpid():
                killed_pids.add(pid)
                os.kill(pid, signal.SIGTERM)
        except Exception:  # noqa: BLE001
            pass
        pid_file.unlink(missing_ok=True)
    # Also terminate stray serve.server and C++ basalt/basalt-vision instances so VRAM & ports free cleanly.
    killed_pids |= _collect_matching_pids(basalt_pats)
    for pat in basalt_pats:
        subprocess.run(["pkill", "-TERM", "-f", pat], check=False)
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        live_now = _collect_matching_pids(basalt_pats)
        killed_pids |= live_now
        ports_busy = any(_port_open(p) for p in wait_ports)
        if not live_now and not ports_busy:
            break
        time.sleep(0.5)
    survivors = _collect_matching_pids(basalt_pats)
    killed_pids |= survivors
    if survivors or any(_port_open(p) for p in wait_ports):
        for pat in basalt_pats:
            subprocess.run(["pkill", "-KILL", "-f", pat], check=False)
        for spid in survivors:
            with contextlib.suppress(OSError):
                os.kill(spid, signal.SIGKILL)
        kill_deadline = time.monotonic() + 8.0
        while time.monotonic() < kill_deadline:
            live_after = _collect_matching_pids(basalt_pats)
            killed_pids |= live_after
            if not live_after and not any(_port_open(p) for p in wait_ports):
                break
            time.sleep(0.3)
    _wait_gpu_pids_cleared(killed_pids)


def wait_for_handover(
    use_tmux: bool,
    check_rag: bool = LLAMA_RAG_ENABLED,
    check_comfy: bool = COMFYUI_ENABLED,
) -> None:
    if os.environ.get("BASALT_HANDOVER_NONCE") != BOOT_NONCE:
        return
    wait_for_health(
        use_tmux,
        int(os.environ.get("BASALT_READY_TIMEOUT", "300")),
        check_rag=check_rag,
        check_comfy=check_comfy,
    )
    # The controller pauses the old tunnel only after this specific candidate is healthy.
    _ = (WORK / ".handover_ready").write_text(BOOT_NONCE, encoding="utf-8")
    activation = WORK / ".handover_activate"
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if activation.exists() and activation.read_text().strip() == BOOT_NONCE:
            return
        time.sleep(1)
    raise RuntimeError("FATAL: timed out waiting for tunnel handover")


def start_runner(session: str, runner: Path, pid_name: str, use_tmux: bool) -> None:
    if use_tmux:
        subprocess.run(["tmux", "new-session", "-d", "-s", session, str(runner)], check=True)
    else:
        proc = subprocess.Popen(["bash", str(runner)], stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True)
        (LOG_DIR / pid_name).write_text(str(proc.pid), encoding="utf-8")


def ensure_tunnel_runner(kind: str, runner: Path, changed: bool, use_tmux: bool) -> None:
    healthy = _tunnel_session_healthy(kind) if use_tmux else _tunnel_alive(kind)
    if healthy and not changed:
        return
    if _kill_tunnel_session(kind):
        time.sleep(1)
    start_runner(_tunnel_session_name(kind), runner,
                 "cloudflared.pid" if kind == "cf" else "ssh_tunnel.pid", use_tmux)


def _http_health_payload_ready(body: str, *, require_loaded: bool = False) -> bool:
    """Evaluate a /health JSON body; when require_loaded=True, wait for Basalt weights to finish loading."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return not require_loaded
    if not isinstance(data, dict):
        return not require_loaded
    st = str(data.get("status", "")).lower()
    if st in ("loading model", "error", "unavailable"):
        return False
    if require_loaded:
        if data.get("loading") is True:
            return False
        if data.get("loaded") is False:
            return False
    return True


def _wait_local_http_ok(
    port: int,
    session: str,
    log_name: str,
    use_tmux: bool,
    timeout_sec: int = 180,
    *,
    require_loaded: bool = False,
) -> None:
    deadline = time.time() + timeout_sec
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                body = resp.read().decode("utf-8", "replace")
                if resp.status == 200 and _http_health_payload_ready(body, require_loaded=require_loaded):
                    log(f"[boot_g4] {session} ready on :{port}: {body.strip()}")
                    return
        except (urllib.error.URLError, OSError):
            pass

        if use_tmux and (not _tmux_has(session)):
            tail = ""
            srv_log = LOG_DIR / log_name
            if srv_log.is_file():
                tail = "\n".join(srv_log.read_text(errors="replace").splitlines()[-30:])
            raise SystemExit(f"[boot_g4] {session} tmux exited early:\n{tail}")
        time.sleep(1.5)
    raise SystemExit(f"[boot_g4] timed out after {timeout_sec}s waiting for {url}")


def _ensure_named_service(
    session: str,
    proc_pat: str,
    pats: tuple[str, ...],
    port: int,
    runner: Path,
    changed: bool,
    pid_name: str,
    log_name: str,
    use_tmux: bool,
    *,
    wait_ready: bool = True,
) -> None:
    healthy = _service_healthy(session, proc_pat, port, use_tmux)
    if healthy and not changed:
        log(f"[boot_g4] keeping active {session} on :{port} unchanged")
        return
    if _kill_named_service(session, pats, pid_name, wait_port=port):
        time.sleep(0.5)
    start_runner(session, runner, pid_name, use_tmux)
    if wait_ready:
        _wait_local_http_ok(port, session, log_name, use_tmux, timeout_sec=180)


def _stop_old_comfyui() -> None:
    """Stop ComfyUI completely so 0 GiB stale PyTorch CUDA context remains before Basalt sizes VRAM."""
    _kill_named_service(
        "comfyui",
        (r"ComfyUI/main\.py", rf"main\.py.*--port[[:space:]]+{COMFYUI_PORT}\b"),
        "comfyui.pid",
        wait_port=COMFYUI_PORT,
    )


def _wait_local_comfyui_ok(use_tmux: bool, timeout_sec: int = 180) -> None:
    deadline = time.time() + timeout_sec
    url = f"http://127.0.0.1:{COMFYUI_PORT}/system_stats"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    log(f"[boot_g4] comfyui ready on :{COMFYUI_PORT}")
                    return
        except (urllib.error.URLError, OSError):
            pass
        if use_tmux and (not _tmux_has("comfyui")):
            tail = ""
            srv_log = LOG_DIR / "comfyui.log"
            if srv_log.is_file():
                tail = "\n".join(srv_log.read_text(errors="replace").splitlines()[-30:])
            raise SystemExit(f"[boot_g4] comfyui tmux exited early:\n{tail}")
        time.sleep(1.5)
    raise SystemExit(f"[boot_g4] timed out after {timeout_sec}s waiting for {url}")


def _stop_old_audio() -> None:
    """Unload any active audio GPU worker and stop audio-server before Basalt sizes VRAM."""
    try:
        hdrs: dict[str, str] = {}
        api_key = os.environ.get("BASALT_KEY", "").strip()
        if not api_key and (WORK / ".api_key").is_file():
            api_key = (WORK / ".api_key").read_text(encoding="utf-8", errors="ignore").strip()
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            f"http://127.0.0.1:{AUDIO_PORT}/free?wait=1",
            data=b"{}",
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8):
            pass
    except Exception:
        pass
    _kill_named_service(
        "audio-server",
        (r"audio_server\.py", rf"audio_server\.py.*--port[[:space:]]+{AUDIO_PORT}\b"),
        "audio_server.pid",
        wait_port=AUDIO_PORT,
    )


def _wait_local_audio_ok(use_tmux: bool, timeout_sec: int = 60, *, wait_resident: bool = False) -> None:
    _wait_local_http_ok(AUDIO_PORT, "audio-server", "audio_server.log", use_tmux, timeout_sec=timeout_sec)
    if not wait_resident:
        return
    deadline = time.time() + max(timeout_sec, 180)
    url = f"http://127.0.0.1:{AUDIO_PORT}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
                if data.get("resident_ready"):
                    loaded = list(data.get("loaded_models") or [])
                    available = list(data.get("available_models") or [])
                    missing = [m for m in available if m not in loaded]
                    if missing:
                        log(
                            f"[boot_g4] WARN: audio-server resident warmup incomplete: "
                            f"missing={missing} errors={data.get('resident_warmup_errors')} last_error={data.get('last_error')!r}"
                        )
                    else:
                        log(f"[boot_g4] audio-server resident warmup ready: loaded={loaded}")
                    return
        except Exception:
            pass
        if use_tmux and not _tmux_has("audio-server"):
            raise SystemExit("[boot_g4] audio-server tmux exited early during resident warmup")
        time.sleep(1.0)
    log("[boot_g4] WARN: audio-server resident warmup timed out; continuing boot")


def _launch_decoupled_services(
    basalt_runner: Path,
    runners: dict[str, tuple[Path, bool]],
    restart_basalt_only: bool,
    *,
    rag_services: Optional[dict[str, tuple[Path, bool]]] = None,
    comfy_runner: Optional[tuple[Path, bool]] = None,
    audio_runner: Optional[tuple[Path, bool]] = None,
    gateway_runner: Optional[tuple[Path, bool]] = None,
    instance_meta_writer: Optional[Callable[[], Path]] = None,
) -> bool:
    use_tmux = shutil.which("tmux") is not None or _ensure_apt_packages(["tmux"])

    # Always stop ComfyUI & audio-server first so PyTorch releases all CUDA context before Basalt computes VRAM budgets.
    _stop_old_comfyui()
    _stop_old_audio()

    if gateway_runner is not None:
        # Leave an already-running rag-gateway alive on PORT during Basalt hot restarts.
        gw_up = _service_healthy("rag-gateway", r"rag_gateway\.py", PORT, use_tmux)
        stop_ports = (BASALT_INTERNAL_PORT,) if gw_up else (BASALT_INTERNAL_PORT, PORT)
        _stop_old_basalt(stop_ports)
    else:
        _kill_named_service("rag-gateway", (r"rag_gateway\.py",), "rag_gateway.pid", wait_port=PORT)
        _stop_old_basalt((PORT, BASALT_INTERNAL_PORT))

    if rag_services:
        # Start embed & rerank llama-servers first so they lock VRAM before Basalt sizes KV pools.
        embed_runner, embed_changed = rag_services["embed"]
        rerank_runner, rerank_changed = rag_services["rerank"]
        _ensure_named_service(
            "llama-embed",
            rf"llama-server.*--port[[:space:]]+{LLAMA_EMBED_PORT}\b",
            (rf"llama-server.*--port[[:space:]]+{LLAMA_EMBED_PORT}\b",),
            LLAMA_EMBED_PORT,
            embed_runner,
            embed_changed,
            "llama_embed.pid",
            "llama_embed.log",
            use_tmux,
            wait_ready=True,
        )
        _ensure_named_service(
            "llama-rerank",
            rf"llama-server.*--port[[:space:]]+{LLAMA_RERANK_PORT}\b",
            (rf"llama-server.*--port[[:space:]]+{LLAMA_RERANK_PORT}\b",),
            LLAMA_RERANK_PORT,
            rerank_runner,
            rerank_changed,
            "llama_rerank.pid",
            "llama_rerank.log",
            use_tmux,
            wait_ready=True,
        )
    else:
        _kill_named_service(
            "llama-embed",
            (rf"llama-server.*--port[[:space:]]+{LLAMA_EMBED_PORT}\b",),
            "llama_embed.pid",
            wait_port=LLAMA_EMBED_PORT,
        )
        _kill_named_service(
            "llama-rerank",
            (rf"llama-server.*--port[[:space:]]+{LLAMA_RERANK_PORT}\b",),
            "llama_rerank.pid",
            wait_port=LLAMA_RERANK_PORT,
        )

    audio_pre_basalt = audio_runner is not None and AUDIO_RESIDENCY == "resident"
    if audio_pre_basalt:
        # Pin resident audio models in VRAM before Basalt computes elastic KV budgets.
        a_runner, _ = audio_runner  # type: ignore[misc]
        start_runner("audio-server", a_runner, "audio_server.pid", use_tmux)
        _wait_local_audio_ok(use_tmux, timeout_sec=240, wait_resident=True)

    start_runner("basalt-server", basalt_runner, "basalt_server.pid", use_tmux)

    if comfy_runner is not None:
        # Wait for Basalt to load weights & size VRAM reserve before launching ComfyUI.
        basalt_port = basalt_listen_port(bool(rag_services), True, audio_runner is not None)
        ready_timeout = int(os.environ.get("BASALT_READY_TIMEOUT", "300"))
        _wait_local_http_ok(
            basalt_port,
            "basalt-server",
            "basalt_server.log",
            use_tmux,
            timeout_sec=ready_timeout,
            require_loaded=True,
        )
        c_runner, _ = comfy_runner
        start_runner("comfyui", c_runner, "comfyui.pid", use_tmux)
        _wait_local_comfyui_ok(use_tmux, timeout_sec=180)

    if audio_runner is not None and not audio_pre_basalt:
        # On-demand audio-server starts with 0 MiB VRAM (lazy worker); start after Basalt/ComfyUI.
        a_runner, _ = audio_runner
        start_runner("audio-server", a_runner, "audio_server.pid", use_tmux)
        _wait_local_audio_ok(use_tmux, timeout_sec=60)

    if instance_meta_writer is not None:
        instance_meta_writer()

    if gateway_runner is not None:
        gw_runner, gw_changed = gateway_runner
        _ensure_named_service(
            "rag-gateway",
            r"rag_gateway\.py",
            (r"rag_gateway\.py",),
            PORT,
            gw_runner,
            gw_changed,
            "rag_gateway.pid",
            "rag_gateway.log",
            use_tmux,
            wait_ready=False,
        )

    if not restart_basalt_only:
        wait_for_handover(
            use_tmux,
            check_rag=bool(rag_services),
            check_comfy=comfy_runner is not None,
        )
        for kind in ("cf", "ssh"):
            if kind not in runners:
                _kill_tunnel_session(kind)
        for kind, (runner, changed) in runners.items():
            ensure_tunnel_runner(kind, runner, changed, use_tmux)
    else:
        for kind, (runner, changed) in runners.items():
            if not _tunnel_alive(kind):
                log(f"[boot_g4] tunnel {kind} is not alive during hot restart; reviving before .boot_ready")
                ensure_tunnel_runner(kind, runner, changed, use_tmux)
    return use_tmux


def wait_for_health(
    use_tmux: bool,
    timeout_sec: int = 300,
    *,
    check_rag: bool = LLAMA_RAG_ENABLED,
    check_comfy: bool = COMFYUI_ENABLED,
    check_audio: bool = AUDIO_ENABLED,
    check_gateway: Optional[bool] = None,
) -> None:
    deadline = time.time() + timeout_sec
    url = f"http://127.0.0.1:{PORT}/health"
    watch_sessions = [("basalt-server", "basalt_server.log")]
    watch_gw = gateway_enabled(check_rag, check_comfy, audio_enabled=check_audio) if check_gateway is None else bool(check_gateway)
    if watch_gw:
        watch_sessions.append(("rag-gateway", "rag_gateway.log"))
    if check_rag:
        watch_sessions += [
            ("llama-embed", "llama_embed.log"),
            ("llama-rerank", "llama_rerank.log"),
        ]
    if check_comfy:
        watch_sessions.append(("comfyui", "comfyui.log"))
    if check_audio:
        watch_sessions.append(("audio-server", "audio_server.log"))
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                body = resp.read().decode("utf-8", "replace")
                if resp.status == 200:
                    try:
                        data = json.loads(body)
                        loaded_ok = bool(data.get("loaded", True))
                        rag_info = data.get("rag") if isinstance(data.get("rag"), dict) else None
                        rag_ok = (
                            not check_rag
                            or (
                                rag_info is not None
                                and bool((rag_info.get("embed") or {}).get("ok"))
                                and bool((rag_info.get("rerank") or {}).get("ok"))
                            )
                        )
                        comfy_info = data.get("comfyui") if isinstance(data.get("comfyui"), dict) else None
                        comfy_ok = (
                            not check_comfy
                            or (comfy_info is not None and bool(comfy_info.get("ok")))
                        )
                        audio_info = data.get("audio") if isinstance(data.get("audio"), dict) else None
                        audio_ok = (
                            not check_audio
                            or (audio_info is not None and bool(audio_info.get("ok")))
                        )
                        if loaded_ok and rag_ok and comfy_ok and audio_ok:
                            log(f"[boot_g4] local health ready: {body.strip()}")
                            return
                    except json.JSONDecodeError:
                        if not check_rag and not check_comfy and not check_audio:
                            log(f"[boot_g4] local health 200: {body.strip()}")
                            return
        except (urllib.error.URLError, OSError):
            pass

        if use_tmux:
            for sess, log_name in watch_sessions:
                if not _tmux_has(sess):
                    tail = ""
                    srv_log = LOG_DIR / log_name
                    if srv_log.is_file():
                        tail = "\n".join(srv_log.read_text(errors="replace").splitlines()[-30:])
                    raise SystemExit(f"[boot_g4] {sess} tmux exited early:\n{tail}")
        time.sleep(2)

    raise SystemExit(f"[boot_g4] timed out after {timeout_sec}s waiting for {url}")


def wait_for_tunnel_ready(tunnel_mode: str, timeout_sec: int = 30) -> None:
    if tunnel_mode == "cf":
        cf_log = LOG_DIR / "cloudflared.log"
        deadline = time.time() + timeout_sec
        stable_hits = 0
        while time.time() < deadline:
            if _tunnel_alive("cf"):
                tail_err = ""
                attempt_lines: list[str] = []
                if cf_log.is_file():
                    recent = cf_log.read_text(errors="replace").splitlines()[-200:]
                    joined = "\n".join(recent)
                    if "[cf-tunnel] starting" in joined:
                        joined = joined.rsplit("[cf-tunnel] starting", 1)[-1]
                    attempt_lines = [ln for ln in joined.splitlines() if ln.strip()]
                    tail_err = "\n".join(attempt_lines).lower()
                if any(
                    bad in tail_err
                    for bad in ("invalid tunnel token", "failed to parse", "unauthorized")
                ):
                    raise SystemExit(
                        "[boot_g4] FATAL: cloudflared rejected tunnel token:\n"
                        + "\n".join(attempt_lines[-20:])
                    )
                stable_hits += 1
                if stable_hits >= 2:
                    return
            else:
                stable_hits = 0
            time.sleep(1)
        tail = ""
        if cf_log.is_file():
            tail = "\n".join(cf_log.read_text(errors="replace").splitlines()[-30:])
        raise SystemExit(
            f"[boot_g4] FATAL: cloudflared tunnel is not alive; refusing to write .boot_ready\n{tail}"
        )

    ssh_log = LOG_DIR / "ssh_tunnel.log"
    deadline = time.time() + timeout_sec
    stable_hits = 0
    while time.time() < deadline:
        if _tunnel_alive("ssh"):
            tail_low = ""
            if ssh_log.is_file():
                recent = ssh_log.read_text(errors="replace").splitlines()[-200:]
                # A successful reconnect is quiet. Previous attempts share this log.
                tail_low = "\n".join(recent).lower().rsplit("[ssh-tunnel] connecting ", 1)[-1]
            if any(
                bad in tail_low
                for bad in (
                    "permission denied",
                    "host key verification failed",
                    "remote port forwarding failed",
                )
            ):
                stable_hits = 0
            else:
                stable_hits += 1
                if stable_hits >= 3:
                    log("[boot_g4] ssh-tunnel connection stable")
                    return
        else:
            stable_hits = 0
        time.sleep(1)

    tail = ""
    if ssh_log.is_file():
        tail = "\n".join(ssh_log.read_text(errors="replace").splitlines()[-30:])
    raise SystemExit(
        f"[boot_g4] FATAL: ssh-tunnel failed to stay connected:\n{tail}"
    )


def write_boot_ready(
    work_dir: Path,
    nonce: str,
    tunnel_mode: str,
    endpoint_url: str,
    ssh_cfg: Optional[dict[str, object]] = None,
) -> Path:
    for kind in tunnel_kinds(tunnel_mode):
        wait_for_tunnel_ready(kind)
    eff_boot = _effective_basalt_defaults()
    payload: dict[str, object] = {
        "nonce": nonce,
        "tunnel_mode": tunnel_mode,
        "endpoint_url": endpoint_url,
        "public_url": endpoint_url,
        "alias": MODEL_ALIAS,
        "model": MODEL_NAME,
        "model_arch": MODEL_ARCH,
        "model_source": MODEL_SOURCE,
        "hf_repo": MODEL_HF_REPO if MODEL_SOURCE == "hf" else "",
        "kv_dtype": KV_DTYPE,
        "kv_pool": BASALT_KV_POOL,
        "single_slot_boost": bool(BASALT_SINGLE_SLOT_BOOST),
        "max_running": _to_int_or_none(eff_boot["max_running"]) or _EFFECTIVE_MAX_RUNNING_INT,
        "spec": _to_int_or_none(eff_boot["spec"]) or 0,
        "port": PORT,
        "basalt_port": basalt_listen_port(),
        "gateway_enabled": gateway_enabled(),
        "rag_enabled": LLAMA_RAG_ENABLED,
        "rag_profile": "compact" if LLAMA_RAG_COMPACT else "full",
        "embed_alias": LLAMA_EMBED_ALIAS if LLAMA_RAG_ENABLED else "",
        "rerank_alias": LLAMA_RERANK_ALIAS if LLAMA_RAG_ENABLED else "",
        "comfyui_enabled": COMFYUI_ENABLED,
        "comfyui_packs": COMFYUI_PACKS if COMFYUI_ENABLED else "",
        "comfyui_port": COMFYUI_PORT if COMFYUI_ENABLED else 0,
        "audio_enabled": AUDIO_ENABLED,
        "audio_packs": AUDIO_PACKS if AUDIO_ENABLED else "",
        "audio_residency": AUDIO_RESIDENCY if AUDIO_ENABLED else "",
        "audio_port": AUDIO_PORT if AUDIO_ENABLED else 0,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if ssh_cfg:
        payload["ssh_target"] = f"{ssh_cfg['user']}@{ssh_cfg['host']}:{ssh_cfg['port']}"
        payload["ssh_forward"] = (
            f"{ssh_cfg['bind_addr']}:{ssh_cfg['remote_port']}->127.0.0.1:{PORT}"
        )
    tmp = work_dir / ".boot_ready.tmp"
    dst = work_dir / ".boot_ready"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    log(f"[boot_g4] wrote {dst} (nonce={nonce} tunnel_mode={tunnel_mode})")
    return dst


def print_access_block(
    tunnel_mode: str,
    endpoint_url: str,
    ssh_cfg: Optional[dict[str, object]] = None,
) -> None:
    tunnel_sess = " + ".join(_tunnel_session_name(k) for k in tunnel_kinds(tunnel_mode))
    parts = ["basalt-server"]
    if LLAMA_RAG_ENABLED:
        parts += ["llama-embed", "llama-rerank"]
    if COMFYUI_ENABLED:
        parts.append("comfyui")
    if AUDIO_ENABLED:
        parts.append("audio-server")
    if gateway_enabled():
        parts.insert(0, "rag-gateway")
    svc_label = " + ".join(parts) + f" + {tunnel_sess}"
    log("=" * 60)
    log(f"[boot_g4] READY — {svc_label}")
    log(f"  Tunnel mode:        {tunnel_mode}")
    log(f"  OpenAI Base URL:    {endpoint_url}/v1")
    log(f"  Anthropic Base URL: {endpoint_url}")
    if LLAMA_RAG_ENABLED:
        log(f"  Embeddings URL:     {endpoint_url}/v1/embeddings ({LLAMA_EMBED_ALIAS})")
        log(f"  Rerank URL:         {endpoint_url}/v1/rerank ({LLAMA_RERANK_ALIAS})")
    if COMFYUI_ENABLED:
        log(f"  ComfyUI Web URL:    {endpoint_url}/ (packs={COMFYUI_PACKS}, login=COMFYUI_KEY/BASALT_KEY)")
    if AUDIO_ENABLED:
        log(
            f"  Audio TTS/STT URL:  {endpoint_url}/v1/audio/{{speech,transcriptions,voices}} "
            f"(packs={AUDIO_PACKS}, residency={AUDIO_RESIDENCY}, idle_unload={0 if AUDIO_RESIDENCY == 'resident' else AUDIO_IDLE_UNLOAD_SEC}s)"
        )
    if ssh_cfg:
        log(
            f"  SSH Reverse Tunnel: {ssh_cfg['user']}@{ssh_cfg['host']}:{ssh_cfg['port']} "
            f"({ssh_cfg['bind_addr']}:{ssh_cfg['remote_port']} -> 127.0.0.1:{PORT})"
        )
    log(f"  Model alias:        {MODEL_ALIAS}")
    log(f"  Model source:       {MODEL_SOURCE} ({MODEL_HF_REPO}/{MODEL_NAME})")
    log(f"  Boot nonce:         {BOOT_NONCE}")
    log("  API key:            (from .api_key / local .env)")
    log(f"  Local listen:       127.0.0.1:{PORT} (basalt=127.0.0.1:{basalt_listen_port()})")
    log("=" * 60)


def run_dry_run() -> int:
    validate_comfyui_config()
    validate_audio_config()
    validate_rag_ports()
    mode = validate_tunnel_mode(TUNNEL_MODE)
    ssh_cfg = resolve_ssh_config(dry_run=True) if "ssh" in tunnel_kinds(mode) else None
    endpoint_url = resolve_endpoint_url(mode, ssh_cfg)

    with tempfile.TemporaryDirectory(prefix="boot_g4_dryrun_") as td:
        work_dir = Path(td)
        log_dir = work_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        cfg_path, key_path = write_config_and_key(work_dir, dry_run=True, tunnel_mode=mode)
        comfy_key_path = write_comfy_key_file(work_dir)
        cmd = discover_basalt_cmd(
            work_dir / "basalt_pkg/bin/basalt",
            sys.executable,
            cfg_path,
            key_path,
            dry_run=True,
        )
        basalt_runner = write_basalt_runner(
            work_dir, log_dir, work_dir / "basalt_pkg", cmd
        )
        sidecar_runners: list[tuple[str, Path]] = []
        if LLAMA_RAG_ENABLED:
            embed_cmd = discover_llama_cmd(
                work_dir / "llama_pkg/bin/llama-server",
                work_dir / LLAMA_EMBED_MODEL,
                LLAMA_EMBED_ALIAS,
                LLAMA_EMBED_PORT,
                key_path,
                "embed",
                dry_run=True,
            )
            rerank_cmd = discover_llama_cmd(
                work_dir / "llama_pkg/bin/llama-server",
                work_dir / LLAMA_RERANK_MODEL,
                LLAMA_RERANK_ALIAS,
                LLAMA_RERANK_PORT,
                key_path,
                "rerank",
                dry_run=True,
            )
            embed_runner, _ = write_llama_runner(
                work_dir, log_dir, work_dir / "llama_pkg/bin", "embed", embed_cmd
            )
            rerank_runner, _ = write_llama_runner(
                work_dir, log_dir, work_dir / "llama_pkg/bin", "rerank", rerank_cmd
            )
            sidecar_runners += [
                ("run_llama_embed.sh", embed_runner),
                ("run_llama_rerank.sh", rerank_runner),
            ]
        if COMFYUI_ENABLED:
            comfy_runner, _ = write_comfyui_runner(
                work_dir, log_dir, work_dir / "ComfyUI", sys.executable
            )
            sidecar_runners.append(("run_comfyui.sh", comfy_runner))
        if AUDIO_ENABLED:
            audio_runner, _ = write_audio_runner(
                work_dir,
                log_dir,
                Path(__file__).resolve().parent / "audio_server.py",
                key_path,
                sys.executable,
                sys.executable,
            )
            sidecar_runners.append(("run_audio_server.sh", audio_runner))
        instance_meta_path = write_instance_meta(
            work_dir,
            comfy_dir=work_dir / "ComfyUI",
            embed_model_path=(work_dir / LLAMA_EMBED_MODEL) if LLAMA_RAG_ENABLED else None,
            rerank_model_path=(work_dir / LLAMA_RERANK_MODEL) if LLAMA_RAG_ENABLED else None,
            rag_enabled=LLAMA_RAG_ENABLED,
            comfy_enabled=COMFYUI_ENABLED,
        )
        if gateway_enabled():
            cfg_obj_tmp = json.loads(cfg_path.read_text(encoding="utf-8"))
            allowed_hosts_list = [str(x) for x in cfg_obj_tmp["server"]["allowed-host"]]
            gw_runner, _ = write_gateway_runner(
                work_dir,
                log_dir,
                sys.executable,
                Path(__file__).resolve().parent / "rag_gateway.py",
                key_path,
                allowed_hosts_list,
                comfy_key_path=comfy_key_path,
                instance_meta_path=instance_meta_path,
            )
            sidecar_runners.append(("run_rag_gateway.sh", gw_runner))
        kh_path: Optional[Path] = None
        tunnel_runners: list[tuple[str, Path]] = []
        if "cf" in tunnel_kinds(mode):
            cf_runner, _ = write_cf_tunnel_runner(
                work_dir,
                log_dir,
                work_dir / "cloudflared",
                work_dir / "cf-tunnel.token",
            )
            tunnel_runners.append(("run_cloudflared.sh", cf_runner))
            assert "cloudflared tunnel --no-autoupdate run" in cf_runner.read_text()
        if "ssh" in tunnel_kinds(mode):
            assert ssh_cfg is not None
            if os.environ.get("DRY_RUN_KNOWN_HOSTS", "0") == "1":
                kh_path = work_dir / "ssh-tunnel.known_hosts"
                kh_path.write_text(
                    f"[{ssh_cfg['host']}]:{ssh_cfg['port']} ssh-ed25519 "
                    "AAAAC3NzaC1lZDI1NTE5AAAAIExampleDryRunHostKey\n",
                    encoding="utf-8",
                )
                kh_path.chmod(0o600)
            ssh_runner, _ = write_ssh_tunnel_runner(
                work_dir,
                log_dir,
                Path("/usr/bin/ssh"),
                work_dir / "ssh-tunnel.key",
                kh_path,
                ssh_cfg,
            )
            tunnel_runners.append(("run_ssh_tunnel.sh", ssh_runner))

        eff_dry = _effective_basalt_defaults()
        ready_payload: dict[str, object] = {
            "nonce": BOOT_NONCE,
            "tunnel_mode": mode,
            "endpoint_url": endpoint_url,
            "public_url": endpoint_url,
            "alias": MODEL_ALIAS,
            "model": MODEL_NAME,
            "model_arch": MODEL_ARCH,
            "model_source": MODEL_SOURCE,
            "hf_repo": MODEL_HF_REPO if MODEL_SOURCE == "hf" else "",
            "kv_dtype": KV_DTYPE,
            "kv_pool": BASALT_KV_POOL,
            "single_slot_boost": bool(BASALT_SINGLE_SLOT_BOOST),
            "max_running": _to_int_or_none(eff_dry["max_running"]) or _EFFECTIVE_MAX_RUNNING_INT,
            "spec": _to_int_or_none(eff_dry["spec"]) or 0,
            "port": PORT,
            "basalt_port": basalt_listen_port(),
            "gateway_enabled": gateway_enabled(),
            "rag_enabled": LLAMA_RAG_ENABLED,
            "rag_profile": "compact" if LLAMA_RAG_COMPACT else "full",
            "embed_alias": LLAMA_EMBED_ALIAS if LLAMA_RAG_ENABLED else "",
            "rerank_alias": LLAMA_RERANK_ALIAS if LLAMA_RAG_ENABLED else "",
            "comfyui_enabled": COMFYUI_ENABLED,
            "comfyui_packs": COMFYUI_PACKS if COMFYUI_ENABLED else "",
            "comfyui_port": COMFYUI_PORT if COMFYUI_ENABLED else 0,
            "audio_enabled": AUDIO_ENABLED,
            "audio_packs": AUDIO_PACKS if AUDIO_ENABLED else "",
            "audio_residency": AUDIO_RESIDENCY if AUDIO_ENABLED else "",
            "audio_port": AUDIO_PORT if AUDIO_ENABLED else 0,
        }
        if ssh_cfg:
            ready_payload["ssh_target"] = f"{ssh_cfg['user']}@{ssh_cfg['host']}:{ssh_cfg['port']}"
            ready_payload["ssh_forward"] = (
                f"{ssh_cfg['bind_addr']}:{ssh_cfg['remote_port']}->127.0.0.1:{PORT}"
            )

        ready_tmp = work_dir / ".boot_ready"
        ready_tmp.write_text(json.dumps(ready_payload, indent=2) + "\n", encoding="utf-8")
        cfg_text = cfg_path.read_text(encoding="utf-8")
        cfg_obj = json.loads(cfg_text)
        ready_text = ready_tmp.read_text(encoding="utf-8")
        cmd_str = " ".join(cmd)

        assert not _http_health_payload_ready(
            '{"status":"ok","loaded":false,"loading":true}', require_loaded=True
        ), "must wait while Basalt is still loading weights"
        assert not _http_health_payload_ready("not-json", require_loaded=True), "malformed JSON must not pass require_loaded"
        assert not _http_health_payload_ready('{"status":"loading model"}', require_loaded=False)
        assert _http_health_payload_ready(
            '{"status":"ok","loaded":true,"loading":false}', require_loaded=True
        ), "must succeed once Basalt reports loaded=true"
        assert _http_health_payload_ready('{"status":"ok"}', require_loaded=False)
        assert "--image-remote-only" not in cmd_str, "unexpected --image-remote-only"
        assert "tools" in BASALT_PKG_ITEMS, "BASALT_PKG_ITEMS missing tools"
        assert "uv.lock" in BASALT_PKG_ITEMS and "pyproject.toml" in BASALT_PKG_ITEMS, (
            "BASALT_PKG_ITEMS missing uv.lock/pyproject.toml"
        )
        pkg_chk = work_dir / "pkg_chk"
        (pkg_chk / "serve").mkdir(parents=True, exist_ok=True)
        assert not _basalt_pkg_complete(pkg_chk), "expected incomplete without tools/"
        (pkg_chk / "tools").mkdir(parents=True, exist_ok=True)
        (pkg_chk / "tools" / "model_file.py").write_text("# placeholder\n", encoding="utf-8")
        assert not _basalt_pkg_complete(pkg_chk), "expected incomplete without tokenizer.py"
        (pkg_chk / "tools" / "tokenizer.py").write_text("# placeholder\n", encoding="utf-8")
        assert _basalt_pkg_complete(pkg_chk), "expected complete with serve/ + tools/model_file.py + tokenizer.py"
        # Modern Basalt with serve/doctor.py must require uv.lock + pyproject.toml and backfill cleanly.
        (pkg_chk / "serve" / "doctor.py").write_text("# doctor\n", encoding="utf-8")
        assert not _basalt_pkg_complete(pkg_chk), "expected incomplete with doctor.py but missing uv.lock/pyproject.toml"
        fake_src = work_dir / "fake_basalt_src"
        fake_src.mkdir(parents=True, exist_ok=True)
        (fake_src / "pyproject.toml").write_text("[project]\nname='basalt'\n", encoding="utf-8")
        (fake_src / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        _backfill_basalt_pkg_metadata(pkg_chk, fake_src)
        assert _basalt_pkg_complete(pkg_chk), "expected complete after backfilling pyproject.toml + uv.lock"
        assert "dry-run-placeholder-key" not in cfg_text, "API key leaked into JSON"
        assert "--answer-room 0" in cmd_str
        assert "--more-samplers on" in cmd_str
        eff = _effective_basalt_defaults()
        expected_flags = [
            ("--max-running", eff["max_running"]),
            ("--drafter", eff["drafter"]),
            ("--spec", eff["spec"]),
            ("--prompt-cache", eff["prompt_cache"]),
            ("--checkpoint-pool-mib", eff["checkpoint_pool_mib"]),
            ("--prompt-cache-root", eff["prompt_cache_root"]),
            ("--prompt-cache-every", eff["prompt_cache_every"]),
            ("--conversation-cache-mib", eff["conversation_cache_mib"]),
            ("--conversation-cache-slots", eff["conversation_cache_slots"]),
            ("--conversation-cache-eviction", eff["conversation_cache_eviction"]),
            ("--vram-reserve-mib", eff["vram_reserve_mib"]),
            ("--ram-reserve-mib", eff["ram_reserve_mib"]),
            ("--conversation-cache-min-free-mib", eff["conversation_cache_min_free_mib"]),
            ("--vision", VISION_MODE),
        ]
        for flag, val in expected_flags:
            if val:
                assert f"{flag} {val}" in cmd_str, f"missing {flag} {val} in {cmd_str}"
        if eff["kv_pool"] and eff["kv_pool"] != "on":
            assert f"--kv-pool {eff['kv_pool']}" in cmd_str, f"missing --kv-pool {eff['kv_pool']} in {cmd_str}"
        else:
            assert "--kv-pool" not in cmd_str, f"unexpected --kv-pool in pure-LLM cmd: {cmd_str}"
        # Exhaustive unit checks for resolve_default_kv_pool / parse_kv_pool_setting / binary help probe.
        assert resolve_default_kv_pool(
            comfy_enabled=False, heavy_video=False, rag_enabled=True, kv_dtype="nvfp4", max_context=1048576, max_running=16
        ) == "on"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=True, rag_enabled=False, kv_dtype="nvfp4", max_context=1048576, max_running=2
        ) == "1048576"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=True, rag_enabled=True, kv_dtype="nvfp4", max_context=1048576, max_running=2
        ) == "786432"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=True, rag_enabled=False, kv_dtype="int8", max_context=1048576, max_running=2
        ) == "524288"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=True, rag_enabled=True, kv_dtype="int8", max_context=1048576, max_running=2
        ) == "393216"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=True, rag_enabled=False, kv_dtype="fp16", max_context=1048576, max_running=2
        ) == "262144"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=True, rag_enabled=True, kv_dtype="fp16", max_context=1048576, max_running=2
        ) == "196608"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=False, rag_enabled=True, kv_dtype="nvfp4", max_context=1048576, max_running=4
        ) == "1048576"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=False, rag_enabled=True, kv_dtype="int8", max_context=1048576, max_running=4
        ) == "786432"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=False, rag_enabled=False, kv_dtype="int8", max_context=1048576, max_running=4
        ) == "1048576"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=False, rag_enabled=True, kv_dtype="fp16", max_context=1048576, max_running=4
        ) == "393216"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=True, rag_enabled=False, kv_dtype="nvfp4", max_context=65536, max_running=2
        ) == "131072"
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=True, wan_720=True, rag_enabled=False, kv_dtype="nvfp4",
            max_context=1048576, max_running=1,
        ) == "524288"
        assert parse_kv_pool_setting("on", comfy_enabled=True) == "on"
        assert parse_kv_pool_setting("full", comfy_enabled=False) == "full"
        assert (
            parse_kv_pool_setting(
                "full",
                comfy_enabled=True,
                heavy_video=True,
                wan_720=False,
                rag_enabled=False,
                kv_dtype="nvfp4",
                max_context=1048576,
                max_running=2,
            )
            == "1048576"
        )
        assert parse_kv_pool_setting("512k", comfy_enabled=True) == "512k"
        assert parse_kv_pool_setting("1M", comfy_enabled=True) == "1M"
        assert _basalt_help_supports_kv_pool_floor("  --kv-pool on|full|N  back every slot's KV")
        assert not _basalt_help_supports_kv_pool_floor("  --no-kv-pool  give every slot fixed context")
        # Multi-architecture Basalt (qwen4exp + museglimmer) & single-slot wide speculative boost self-checks.
        assert infer_basalt_model_arch("Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt", "nokeepai/Muse-Glimmer-1.5-30B-Unbound-Basalt") == "museglimmer"
        assert infer_basalt_model_arch("Muse-Glimmer-1.5-30B-NVFP4.basalt", "jesdga/Muse-Glimmer-1.5-Basalt") == "museglimmer"
        assert infer_basalt_model_arch("Swift-Qwen4-35B-A3B-Heretic-Cyber-MXFP8-Multilingual-Fix.basalt", "CreeJee/Swift-Qwen4-35B-A3B-Heretic-Cyber-Multilingual-Fix-Basalt") == "qwen4exp"
        assert estimate_llm_vram_gib("Muse-Glimmer-1.5-30B-NVFP4.basalt", "") == 20.0
        assert estimate_llm_vram_gib("Swift-Qwen4-35B-A3B-Heretic-Cyber-MXFP8-Multilingual-Fix.basalt", "") == 57.6
        assert estimate_llm_vram_gib("Swift-Qwen4-35B-A3B-Heretic-Cyber-NVFP4-Q8PLE-Multilingual-Fix.basalt", "") == 32.0
        assert _min_valid_basalt_bytes("Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt") == (16 << 30)
        assert _min_valid_basalt_bytes("Muse-Glimmer-1.5-30B-NVFP4.basalt") <= 19_300_000_000
        assert resolve_effective_spec("qwen4exp", max_running=1, raw_spec="") == "32"
        assert resolve_effective_spec("qwen4exp", max_running=1, raw_spec="64") == "32"
        assert resolve_effective_spec("qwen4exp", max_running=16, raw_spec="") == ""
        assert resolve_effective_spec("museglimmer", max_running=1, raw_spec="") == "16"
        assert resolve_effective_spec("museglimmer", max_running=1, raw_spec="32") == "16"
        assert resolve_effective_max_running(raw_max_running="16", single_slot_boost=True, warn=False) == 1
        assert resolve_effective_max_running(raw_max_running="16", single_slot_boost=False, warn=False) == 16
        assert resolve_vision_mode("OFF", model_arch="museglimmer") == "off"
        assert resolve_vision_mode("DYNAMIC", model_arch="museglimmer") == "dynamic"
        assert resolve_vision_mode("cpu", model_arch="museglimmer") == "dynamic"
        assert resolve_vision_mode("0", model_arch="museglimmer") == "dynamic"
        assert resolve_vision_mode("0", model_arch="qwen4exp") == "0"
        assert resolve_kv_dtype("fp8", "museglimmer") == "fp8"
        assert resolve_kv_dtype("k8v4", "museglimmer") == "int8"
        assert resolve_kv_dtype("k8v4", "qwen4exp") == "k8v4"
        assert resolve_kv_dtype("fp8", "qwen4exp") == "int8"
        # Muse Glimmer fp8 KV cache belongs to the 8-bit tier (same pool floor as int8, not halved like fp16).
        assert resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=True, rag_enabled=True, kv_dtype="fp8", max_context=1048576, max_running=2
        ) == resolve_default_kv_pool(
            comfy_enabled=True, heavy_video=True, rag_enabled=True, kv_dtype="int8", max_context=1048576, max_running=2
        )
        # resolve_audio_residency uses 42.0 GiB (43008 MiB) for wan_720 + rag_enabled.
        res_mode_ok, _ = resolve_audio_residency(
            "resident",
            ["qwen3-asr"],
            comfy_enabled=True,
            heavy_video=True,
            wan_720=True,
            rag_enabled=True,
            rag_compact=True,
            is_mxfp8=False,
            total_vram_gib=95.6,
            basalt_vram_gib=25.5,
        )
        assert res_mode_ok == "resident", "expected 95.6 - 25.5 - 7.5 - 42.0 - 4.3 = 16.3 GiB to pass (would fail under stale 43.0)"
        # _basalt_pkg_models_ok rejects pre-v0.11 packages lacking `.basalt_models`, and prebuilt staleness check works.
        legacy_pkg = work_dir / "legacy_basalt_pkg"
        legacy_pkg.mkdir(parents=True, exist_ok=True)
        assert not _basalt_pkg_models_ok(legacy_pkg, "qwen4exp")
        (legacy_pkg / ".basalt_models").write_text("qwen4exp\n", encoding="utf-8")
        assert _basalt_pkg_models_ok(legacy_pkg, "qwen4exp")
        assert not _basalt_pkg_models_ok(legacy_pkg, "museglimmer")
        ok_stale_c, _ = _check_staged_basalt_against_prebuilt(
            legacy_pkg,
            "prebuilt-oldcommit1",
            prebuilt_mode="auto",
            build_mode="auto",
            prebuilt_url="",
            prebuilt_sha256="",
            resolved_manifest={"commit": "newcommit2", "sha256": "a" * 64, "models": "qwen4exp,museglimmer"},
        )
        assert not ok_stale_c
        ok_offline, _ = _check_staged_basalt_against_prebuilt(
            legacy_pkg,
            "prebuilt-oldcommit1",
            prebuilt_mode="auto",
            build_mode="auto",
            prebuilt_url="",
            prebuilt_sha256="",
            manifest_resolver=lambda: None,
        )
        assert ok_offline
        (legacy_pkg / ".basalt_models").write_text("qwen4exp,museglimmer\n", encoding="utf-8")
        ok_match, _ = _check_staged_basalt_against_prebuilt(
            legacy_pkg,
            "prebuilt-newcommit2",
            prebuilt_mode="auto",
            build_mode="auto",
            prebuilt_url="",
            prebuilt_sha256="",
            resolved_manifest={"commit": "newcommit2", "sha256": "a" * 64, "models": "qwen4exp,museglimmer"},
        )
        assert ok_match
        # _has_incomplete_marker_for must NOT be fooled by unrelated .incomplete files in WORK/.cache.
        inc_root = work_dir / "inc_iso"
        inc_dl = inc_root / ".cache" / "huggingface" / "download"
        inc_dl.mkdir(parents=True, exist_ok=True)
        (inc_dl / "unrelated_other_model.gguf.abc.incomplete").write_bytes(b"x")
        assert not _has_incomplete_marker_for(inc_root, inc_root / "my_target.basalt")
        (inc_dl / "my_target.basalt.xyz.incomplete").write_bytes(b"x")
        assert _has_incomplete_marker_for(inc_root, inc_root / "my_target.basalt")
        assert _basalt_models_cmake_arg("qwen4exp;museglimmer") == "qwen4exp;museglimmer"
        assert _basalt_models_cover("qwen4exp,museglimmer", "museglimmer")
        assert not _basalt_models_cover("qwen4exp", "museglimmer")
        assert _basalt_models_cover("all", "museglimmer")
        assert cfg_obj["models"][0]["vision"] == _vision_json_value(VISION_MODE), (
            f"unexpected JSON vision: {cfg_obj['models'][0]['vision']!r}"
        )
        if BASALT_VRAM_RESERVE_MIB > 0:
            assert cfg_obj["engine"]["vram-reserve-mib"] == BASALT_VRAM_RESERVE_MIB
        if BASALT_RAM_RESERVE_MIB > 0:
            assert cfg_obj["engine"]["ram-reserve-mib"] == BASALT_RAM_RESERVE_MIB
        assert BOOT_NONCE in ready_text
        assert f'"tunnel_mode": "{mode}"' in ready_text
        assert f'"kv_dtype": "{KV_DTYPE}"' in ready_text
        assert _apt_binary_name("ninja-build") == "ninja"
        assert _apt_binary_name("openssh-client") == "ssh"
        sh_env = work_dir / "fake_hf_env"
        sh_env.write_text("#!/usr/bin/env python3\nprint('ok')\n", encoding="utf-8")
        sh_env.chmod(0o755)
        resolved_env_py = _resolve_script_python(sh_env)
        assert resolved_env_py is not None and Path(resolved_env_py).is_file(), (
            f"failed to resolve #!/usr/bin/env python3: {resolved_env_py!r}"
        )
        sh_dir = work_dir / "fake_hf_direct"
        sh_dir.write_text(f"#!{sys.executable}\nprint('ok')\n", encoding="utf-8")
        assert _resolve_script_python(sh_dir) == sys.executable
        dl_test_root = work_dir / "hf_prog"
        dl_inc = dl_test_root / ".cache" / "huggingface" / "download"
        dl_inc.mkdir(parents=True, exist_ok=True)
        (dl_inc / "model.basalt.etag123.incomplete").write_bytes(b"x" * 4096)
        fb, ab = _measure_hf_progress_bytes(dl_test_root, dl_test_root / "model.basalt", [])
        assert fb == 4096 and ab >= 4096, f"unexpected progress measurement: fb={fb} ab={ab}"
        # Verify timed process-group killer cleanly reaps hung children on timeout without zombie spin.
        t_kill0 = time.monotonic()
        try:
            _run_timed_pg([sys.executable, "-c", "import time; time.sleep(10)"], timeout_sec=0.25, check=True)
            raise AssertionError("expected TimeoutExpired")
        except subprocess.TimeoutExpired:
            pass
        assert (time.monotonic() - t_kill0) < 1.2, "_kill_pgid spun on zombie process instead of reaping promptly"
        assert not _ACTIVE_CHILD_PGIDS, f"leaked tracked child pgids: {_ACTIVE_CHILD_PGIDS}"

        # Verify prebuilt archive verification (SHA256 match, mismatch rejection, missing SHA256, tar traversal).
        pb_src = work_dir / "pb_src"
        (pb_src / "bin").mkdir(parents=True, exist_ok=True)
        fake_bin = pb_src / "bin" / "demo_bin"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        pb_tgz = work_dir / "pb_ok.tar.gz"
        with tarfile.open(pb_tgz, "w:gz") as tf:
            tf.add(pb_src / "bin", arcname="bin")
        pb_sha = hashlib.sha256(pb_tgz.read_bytes()).hexdigest()
        pb_dest = work_dir / "pb_dest"
        got_pb = _try_fetch_prebuilt_archive(
            "demo",
            pb_tgz.as_uri(),
            pb_sha,
            pb_dest,
            lambda d: (d / "bin" / "demo_bin") if (d / "bin" / "demo_bin").is_file() else None,
            commit_marker_name=".demo_commit",
            commit_label="deadbeef99",
            mode="auto",
            allow_file_url=True,
        )
        assert got_pb == pb_dest / "bin" / "demo_bin"
        assert (pb_dest / ".demo_commit").read_text(encoding="utf-8").strip() == "prebuilt-deadbeef99"

        # Verify manifest discovery: valid entry, singleflight cache, driver mismatch rejection, untrusted host rejection.
        mf_path = work_dir / "prebuilt-manifest.json"
        mf_obj = {
            "schema_version": 1,
            "arch": "sm_120",
            "os": "linux-x64",
            "cuda_version": "13.0",
            "min_driver": 580,
            "basalt": {
                "filename": pb_tgz.name,
                "url": pb_tgz.as_uri(),
                "sha256": pb_sha,
                "commit": "0a7208ec7f",
                "models": "qwen4exp,museglimmer",
                "cuda_version": "13.0",
                "min_driver": 580,
            },
            "llama": {
                "filename": pb_tgz.name,
                "url": "https://evil.example.invalid/llama.tar.gz",
                "sha256": pb_sha,
                "commit": "1234567890",
            },
        }
        mf_path.write_text(json.dumps(mf_obj), encoding="utf-8")
        mf_res = _resolve_prebuilt_from_manifest(
            "basalt",
            manifest_url=mf_path.as_uri(),
            mode="auto",
            allow_file_url=True,
            driver_major_override=585,
            check_cublas=False,
        )
        assert mf_res is not None and mf_res["sha256"] == pb_sha and mf_res["commit"] == "0a7208ec7f"
        assert _resolve_prebuilt_from_manifest(
            "basalt",
            manifest_url=mf_path.as_uri(),
            mode="auto",
            allow_file_url=True,
            driver_major_override=585,
            check_cublas=False,
            required_models="qwen4exp,mistral5",
        ) is None
        assert _resolve_prebuilt_from_manifest(
            "basalt",
            manifest_url=mf_path.as_uri(),
            mode="auto",
            allow_file_url=True,
            driver_major_override=570,
            check_cublas=False,
        ) is None
        assert _resolve_prebuilt_from_manifest(
            "llama",
            manifest_url=mf_path.as_uri(),
            mode="auto",
            allow_file_url=True,
            driver_major_override=585,
            check_cublas=False,
        ) is None
        assert _resolve_prebuilt_from_manifest(
            "basalt",
            manifest_url="none",
            mode="auto",
            allow_file_url=True,
            check_cublas=False,
        ) is None
        _PREBUILT_MANIFEST_CACHE.pop(mf_path.as_uri(), None)

        assert _try_fetch_prebuilt_archive(
            "demo", pb_tgz.as_uri(), "0" * 64, work_dir / "pb_bad_sha",
            lambda d: d / "bin" / "demo_bin", commit_marker_name=".demo_commit", mode="auto", allow_file_url=True,
        ) is None
        assert _try_fetch_prebuilt_archive(
            "demo", pb_tgz.as_uri(), "", work_dir / "pb_no_sha",
            lambda d: d / "bin" / "demo_bin", commit_marker_name=".demo_commit", mode="auto", allow_file_url=True,
        ) is None
        bad_tgz = work_dir / "pb_evil.tar.gz"
        with tarfile.open(bad_tgz, "w:gz") as tf:
            ti = tarfile.TarInfo(name="../escape.txt")
            ti.size = 2
            import io as _io
            tf.addfile(ti, _io.BytesIO(b"hi"))
        bad_sha = hashlib.sha256(bad_tgz.read_bytes()).hexdigest()
        assert _try_fetch_prebuilt_archive(
            "demo", bad_tgz.as_uri(), bad_sha, work_dir / "pb_evil_dest",
            lambda d: d / "bin" / "demo_bin", commit_marker_name=".demo_commit", mode="auto", allow_file_url=True,
        ) is None

        # Verify runner log rotation markers are present.
        b_runner_txt = basalt_runner.read_text(encoding="utf-8")
        assert "LOG_MAX_BYTES" in b_runner_txt and "${_lf}.1" in b_runner_txt
        # Verify resilient venv creation with --system-site-packages (works even without python3-venv/ensurepip).
        test_venv_py = _create_venv(work_dir / "test_comfy_venv", system_site_packages=True, with_pip=True)
        assert test_venv_py.is_file() and _venv_has_pip(test_venv_py), f"venv missing pip: {test_venv_py}"
        assert cfg_obj["server"]["port"] == basalt_listen_port(), (
            f"unexpected basalt port: {cfg_obj['server']['port']}"
        )
        runners_by_name = {label: path.read_text(encoding="utf-8") for label, path in sidecar_runners}
        if LLAMA_RAG_ENABLED:
            e_txt = runners_by_name["run_llama_embed.sh"]
            r_txt = runners_by_name["run_llama_rerank.sh"]
            assert "--embedding --pooling last" in e_txt
            assert "--reranking --pooling rank --embedding" in r_txt
            assert "--api-key-file" in e_txt and "--api-key-file" in r_txt
            assert "dry-run-placeholder-key" not in e_txt and "dry-run-placeholder-key" not in r_txt
            assert f"-c {LLAMA_CTX_SIZE}" in e_txt and f"--parallel {LLAMA_PARALLEL}" in e_txt
        if COMFYUI_ENABLED:
            c_txt = runners_by_name["run_comfyui.sh"]
            assert f"--port {COMFYUI_PORT}" in c_txt
            assert f"--reserve-vram {COMFYUI_RESERVE_VRAM}" in c_txt
            assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in c_txt
            assert "stdbuf -i0 -o0 tr" in c_txt and "read -r -t 2" in c_txt
            if not COMFYUI_ALLOW_HIGHVRAM:
                assert "--highvram" not in c_txt and "--gpu-only" not in c_txt
            # Cross-verify comfy_workflows.py default asset names match COMFYUI_PACK_SPECS targets 1-for-1.
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import comfy_workflows as _cw
            all_targets = {rel for files in COMFYUI_PACK_SPECS.values() for _, _, rel, _ in files}
            for expected_rel in (
                f"models/diffusion_models/{_cw.DEFAULT_QWEN_IMAGE_UNET}",
                f"models/diffusion_models/{_cw.DEFAULT_QWEN_IMAGE_UNC_UNET}",
                f"models/loras/{_cw.DEFAULT_QWEN_IMAGE_UNC_LORA}",
                f"models/text_encoders/{_cw.DEFAULT_QWEN_IMAGE_CLIP}",
                f"models/vae/{_cw.DEFAULT_QWEN_IMAGE_VAE}",
                f"models/checkpoints/{_cw.DEFAULT_NOOBAI_CKPT}",
                f"models/latent_upscale_models/{_cw.DEFAULT_LTX25_UPSCALER}",
                f"models/diffusion_models/{_cw.DEFAULT_LTX25_UNC_UNET}",
                f"models/text_encoders/{_cw.DEFAULT_LTX25_UNC_CLIP}",
                f"models/vae/{_cw.DEFAULT_LTX25_UNC_VIDEO_VAE}",
                f"models/vae/{_cw.DEFAULT_LTX25_UNC_AUDIO_VAE}",
                f"models/diffusion_models/{_cw.DEFAULT_WAN22_I2V_HIGH_FP16}",
                f"models/diffusion_models/{_cw.DEFAULT_WAN22_I2V_LOW_FP16}",
                f"models/text_encoders/{_cw.DEFAULT_WAN22_CLIP}",
                f"models/vae/{_cw.DEFAULT_WAN22_VAE}",
                f"models/loras/{_cw.DEFAULT_WAN22_I2V_LORA_HIGH}",
                f"models/loras/{_cw.DEFAULT_WAN22_I2V_LORA_LOW}",
            ):
                assert expected_rel in all_targets, f"workflow default missing from COMFYUI_PACK_SPECS: {expected_rel}"
        meta_text = instance_meta_path.read_text(encoding="utf-8")
        meta_obj = json.loads(meta_text)
        assert "dry-run-placeholder-key" not in meta_text, "API key leaked into instance_meta.json"
        assert meta_obj["basalt"]["alias"] == MODEL_ALIAS
        assert meta_obj["basalt"]["weight_file"] == MODEL_NAME
        expected_hf_repo = MODEL_HF_REPO if MODEL_SOURCE != "drive" else ""
        assert meta_obj["basalt"]["hf_repo"] == expected_hf_repo
        assert meta_obj["basalt"]["kv_dtype"] == KV_DTYPE
        assert meta_obj["basalt"]["kv_pool"] == eff["kv_pool"]
        if gateway_enabled():
            g_txt = runners_by_name["run_rag_gateway.sh"]
            assert f"--port {PORT}" in g_txt and f"127.0.0.1:{BASALT_INTERNAL_PORT}" in g_txt
            assert f"--instance-meta-file {instance_meta_path}" in g_txt
            if LLAMA_RAG_ENABLED:
                assert f"--embed-alias {LLAMA_EMBED_ALIAS}" in g_txt
                assert f"--rerank-alias {LLAMA_RERANK_ALIAS}" in g_txt
                assert "--disable-rag" not in g_txt
            else:
                assert "--disable-rag" in g_txt
            if COMFYUI_ENABLED:
                assert f"--comfy-url http://127.0.0.1:{COMFYUI_PORT}" in g_txt
                assert f"--comfy-packs {COMFYUI_PACKS}" in g_txt
            else:
                assert "--comfy-url" not in g_txt
            if AUDIO_ENABLED:
                assert f"--audio-url http://127.0.0.1:{AUDIO_PORT}" in g_txt
                assert f"--audio-packs {AUDIO_PACKS}" in g_txt
                a_txt = runners_by_name["run_audio_server.sh"]
                assert f"--port {AUDIO_PORT}" in a_txt and f"--packs {AUDIO_PACKS}" in a_txt
                assert f"--residency {AUDIO_RESIDENCY}" in a_txt
                assert meta_obj["audio"]["enabled"] is True
                assert meta_obj["audio"]["packs"] == AUDIO_PACKS
                assert meta_obj["audio"]["residency"] == AUDIO_RESIDENCY
                assert ready_payload["audio_enabled"] is True
                assert ready_payload["audio_packs"] == AUDIO_PACKS
                assert ready_payload["audio_residency"] == AUDIO_RESIDENCY
            else:
                assert "--audio-url" not in g_txt
                assert "run_audio_server.sh" not in runners_by_name
                assert meta_obj["audio"]["enabled"] is False
                assert ready_payload["audio_enabled"] is False
        else:
            assert not sidecar_runners
        for t_label, t_path in tunnel_runners:
            t_text = t_path.read_text(encoding="utf-8")
            if t_label == "run_cloudflared.sh":
                assert "cloudflared tunnel --no-autoupdate run" in t_text
            else:
                allowed = cfg_obj["server"]["allowed-host"]
                assert "127.0.0.1" in allowed and "localhost" in allowed
                for needle in (
                    "while true",
                    "-N",
                    "BatchMode=yes",
                    "ExitOnForwardFailure=yes",
                    "IdentitiesOnly=yes",
                    "-R",
                    "--",
                ):
                    assert needle in t_text, f"missing {needle!r} in {t_label}"
                expected_strict = (
                    "StrictHostKeyChecking=yes"
                    if (kh_path is not None and ssh_cfg["strict_host_key"] != "accept-new")
                    else "StrictHostKeyChecking=accept-new"
                )
                assert expected_strict in t_text, f"expected {expected_strict!r}"

        print(
            f"=== DRY-RUN TUNNEL_MODE={mode} ENDPOINT={endpoint_url} "
            f"MODEL_SOURCE={MODEL_SOURCE} MODEL_HF_REPO={MODEL_HF_REPO} "
            f"RAG={LLAMA_RAG_ENABLED}({'compact' if LLAMA_RAG_COMPACT else 'full'}) "
            f"COMFYUI={COMFYUI_ENABLED}({COMFYUI_PACKS}) ==="
        )
        print("=== DRY-RUN .boot_ready ===")
        print(ready_text)
        print("=== DRY-RUN basalt_config.json ===")
        print(cfg_text)
        print("=== DRY-RUN run_basalt.sh ===")
        print(basalt_runner.read_text(encoding="utf-8"))
        for r_label, r_path in sidecar_runners:
            print(f"=== DRY-RUN {r_label} ===")
            print(r_path.read_text(encoding="utf-8"))
        for t_label, t_path in tunnel_runners:
            print(f"=== DRY-RUN {t_label} ===")
            print(t_path.read_text(encoding="utf-8"))
        print("DRY_RUN_OK")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--restart-basalt-only", action="store_true")
    ap.add_argument("--rebuild-basalt", action="store_true")
    ap.add_argument("--attach-ssh", action="store_true", help="Add SSH to an already running CF deployment")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        return run_dry_run()

    validate_comfyui_config()
    validate_audio_config()
    validate_rag_ports()
    mode = validate_tunnel_mode(TUNNEL_MODE)
    ssh_cfg = resolve_ssh_config(dry_run=False) if "ssh" in tunnel_kinds(mode) else None
    endpoint_url = resolve_endpoint_url(mode, ssh_cfg)

    def _handle_term(signum: int, _frame: object) -> None:
        log(f"[boot_g4] received signal {signum}; terminating active child process groups...")
        _cleanup_active_children(from_signal=True)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)

    log(
        f"[boot_g4] starting (model_source={MODEL_SOURCE} tunnel_mode={mode} "
        f"rag={LLAMA_RAG_ENABLED} comfyui={COMFYUI_ENABLED}[{COMFYUI_PACKS}] nonce={BOOT_NONCE})"
    )
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _lock_fh = acquire_boot_lock()
    try:
        if args.attach_ssh:
            ready_file = WORK / ".boot_ready"
            if not ready_file.is_file():
                raise SystemExit("attach-ssh requires an active deployment with /content/work/.boot_ready")
            ready = json.loads(ready_file.read_text(encoding="utf-8"))
            if mode != "both" or not ssh_cfg or ready.get("tunnel_mode") not in ("cf", "both"):
                raise SystemExit("attach-ssh requires an existing Cloudflare deployment and TUNNEL_MODE=both")
            cfg_file = WORK / "basalt_config.json"
            if cfg_file.is_file():
                cfg_obj = json.loads(cfg_file.read_text(encoding="utf-8"))
                allowed_hosts = cfg_obj.get("server", {}).get("allowed-host", [])
                if not any(h in allowed_hosts for h in ("127.0.0.1", "localhost")):
                    raise SystemExit(
                        "attach-ssh: running basalt_config.json allowed-host lacks 127.0.0.1/localhost; "
                        "run ctl_g4.sh restart-basalt first"
                    )
            wait_for_health(use_tmux=False, timeout_sec=6, check_rag=False, check_comfy=False, check_gateway=False)
            wait_for_tunnel_ready("cf")
            runner, changed = write_ssh_tunnel_runner(WORK, LOG_DIR, ensure_ssh_client(), find_ssh_key(),
                                                      find_ssh_known_hosts(), ssh_cfg)
            ensure_tunnel_runner("ssh", runner, changed, shutil.which("tmux") is not None)
            wait_for_tunnel_ready("ssh")
            ready["tunnel_mode"] = mode
            ready["ssh_forward"] = f"{ssh_cfg['bind_addr']}:{ssh_cfg['remote_port']}->127.0.0.1:{PORT}"
            ready["ssh_target"] = f"{ssh_cfg['user']}@{ssh_cfg['host']}:{ssh_cfg['port']}"
            tmp = WORK / ".boot_ready.tmp"
            tmp.write_text(json.dumps(ready) + "\n", encoding="utf-8")
            os.replace(tmp, WORK / ".boot_ready")
            log("[boot_g4] SSH connector started alongside Cloudflare")
            return 0
        (WORK / ".boot_ready").unlink(missing_ok=True)
        hardware_fuse()
        if MODEL_SOURCE == "drive" and not DRIVE_ROOT.is_dir():
            raise SystemExit(f"[boot_g4] MODEL_SOURCE=drive but Drive not mounted at {DRIVE_ROOT}")

        # Fast HEAD preflight so any gated/missing HF file fails in <2s instead of after minutes of building/downloading.
        _preflight_hf_assets(allow_skip_if_present=args.restart_basalt_only)

        # Verify NVMe headroom before downloading large weights; auto-prune inactive weights if switching presets.
        ensure_disk_headroom_for_models(COMFYUI_DIR)

        rebuild = args.rebuild_basalt or (os.environ.get("BASALT_REBUILD", "0") == "1")
        rebuild_llama = os.environ.get("LLAMA_REBUILD", "0") == "1"

        def _prepare_tunnel_tools() -> dict[str, Path]:
            return {kind: ensure_cloudflared() if kind == "cf" else ensure_ssh_client()
                    for kind in tunnel_kinds(mode)}

        def _fetch_assets(allow_skip: bool) -> dict[str, Path]:
            stage_model(allow_skip_if_present=allow_skip)
            return _prepare_tunnel_tools()

        def _fetch_rag_models(allow_skip: bool) -> tuple[Path, Path]:
            # When ComfyUI is enabled, pull GGUFs serially to minimize peak cache disk usage.
            if COMFYUI_ENABLED:
                e_p = download_gguf_hf(LLAMA_EMBED_HF_REPO, LLAMA_EMBED_MODEL, allow_skip_if_present=allow_skip)
                r_p = download_gguf_hf(LLAMA_RERANK_HF_REPO, LLAMA_RERANK_MODEL, allow_skip_if_present=allow_skip)
                return e_p, r_p
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as mpool:
                f_e = mpool.submit(
                    download_gguf_hf,
                    LLAMA_EMBED_HF_REPO,
                    LLAMA_EMBED_MODEL,
                    allow_skip_if_present=allow_skip,
                )
                f_r = mpool.submit(
                    download_gguf_hf,
                    LLAMA_RERANK_HF_REPO,
                    LLAMA_RERANK_MODEL,
                    allow_skip_if_present=allow_skip,
                )
                return f_e.result(), f_r.result()

        def _stage_comfyui_models_safe(allow_skip: bool) -> list[Path]:
            comfy_dir, _ = _ensure_comfyui_repo()
            return stage_comfyui_models(comfy_dir, allow_skip_if_present=allow_skip)

        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=8 if (LLAMA_RAG_ENABLED or COMFYUI_ENABLED or AUDIO_ENABLED) else 3
        )
        pool_failed = False
        try:
            # Overlap all independent Stage 1 builds/installs with Stage 2 model downloads
            # (Basalt, RAG GGUFs, ComfyUI packs, and Audio repos all stage into disjoint directories).
            f_bin = pool.submit(ensure_basalt_binary, rebuild)
            f_assets = pool.submit(_fetch_assets, args.restart_basalt_only)
            f_llama_bin = pool.submit(ensure_llama_server_binary, rebuild_llama) if LLAMA_RAG_ENABLED else None
            f_rag_models = pool.submit(_fetch_rag_models, args.restart_basalt_only) if LLAMA_RAG_ENABLED else None
            f_comfy_install = pool.submit(ensure_comfyui_install) if COMFYUI_ENABLED else None
            f_comfy_models = pool.submit(_stage_comfyui_models_safe, args.restart_basalt_only) if COMFYUI_ENABLED else None
            f_audio_install = pool.submit(ensure_audio_install) if AUDIO_ENABLED else None
            f_audio_models = pool.submit(stage_audio_models, args.restart_basalt_only) if AUDIO_ENABLED else None

            active_futs = [
                f
                for f in (
                    f_bin,
                    f_assets,
                    f_llama_bin,
                    f_rag_models,
                    f_comfy_install,
                    f_comfy_models,
                    f_audio_install,
                    f_audio_models,
                )
                if f is not None
            ]
            done, not_done = concurrent.futures.wait(
                active_futs, return_when=concurrent.futures.FIRST_EXCEPTION
            )
            first_exc: Optional[BaseException] = None
            for f in done:
                exc = f.exception()
                if exc is not None:
                    first_exc = exc
                    break
            if first_exc is not None:
                pool_failed = True
                log(f"[boot_g4] parallel stage failed fast ({type(first_exc).__name__}: {first_exc}); terminating sibling tasks")
                for pending in not_done:
                    pending.cancel()
                _cleanup_active_children()
                raise first_exc

            basalt_bin, pkg_root = f_bin.result()
            tunnel_bin = f_assets.result()
            llama_bin_pair = f_llama_bin.result() if f_llama_bin is not None else None
            rag_model_pair = f_rag_models.result() if f_rag_models is not None else None
            comfy_install_pair = f_comfy_install.result() if f_comfy_install is not None else None
            if f_comfy_models is not None:
                f_comfy_models.result()
            audio_install_pair = f_audio_install.result() if f_audio_install is not None else None
            if f_audio_models is not None:
                f_audio_models.result()
        finally:
            pool.shutdown(wait=not pool_failed, cancel_futures=pool_failed)

        # Release any shared HF cache directories once all parallel downloads have completed.
        _cleanup_hf_caches()

        comfy_runner_pair: Optional[tuple[Path, bool]] = None
        if COMFYUI_ENABLED:
            assert comfy_install_pair is not None
            comfy_dir, comfy_py = comfy_install_pair
            comfy_runner_pair = write_comfyui_runner(WORK, LOG_DIR, comfy_dir, comfy_py)

        python_bin = ensure_basalt_python(pkg_root)
        cfg_path, key_path = write_config_and_key(WORK, dry_run=False, tunnel_mode=mode)
        comfy_key_path = write_comfy_key_file(WORK)

        audio_runner_pair: Optional[tuple[Path, bool]] = None
        if AUDIO_ENABLED:
            assert audio_install_pair is not None
            asr_py, tts_py = audio_install_pair
            audio_script = DEPLOY_DIR / "audio_server.py"
            if not audio_script.is_file():
                audio_script = Path(__file__).resolve().parent / "audio_server.py"
            if not audio_script.is_file():
                raise SystemExit(f"[boot_g4] FATAL: missing audio_server.py (checked {DEPLOY_DIR})")
            audio_runner_pair = write_audio_runner(WORK, LOG_DIR, audio_script, key_path, asr_py, tts_py)
        basalt_cmd = discover_basalt_cmd(
            basalt_bin, python_bin, cfg_path, key_path, dry_run=False
        )
        basalt_runner = write_basalt_runner(WORK, LOG_DIR, pkg_root, basalt_cmd)

        rag_services: Optional[dict[str, tuple[Path, bool]]] = None
        if LLAMA_RAG_ENABLED:
            assert llama_bin_pair is not None and rag_model_pair is not None
            llama_bin, llama_pkg_bin = llama_bin_pair
            embed_model_path, rerank_model_path = rag_model_pair
            embed_cmd = discover_llama_cmd(
                llama_bin,
                embed_model_path,
                LLAMA_EMBED_ALIAS,
                LLAMA_EMBED_PORT,
                key_path,
                "embed",
                dry_run=False,
            )
            rerank_cmd = discover_llama_cmd(
                llama_bin,
                rerank_model_path,
                LLAMA_RERANK_ALIAS,
                LLAMA_RERANK_PORT,
                key_path,
                "rerank",
                dry_run=False,
            )
            rag_services = {
                "embed": write_llama_runner(WORK, LOG_DIR, llama_pkg_bin, "embed", embed_cmd),
                "rerank": write_llama_runner(WORK, LOG_DIR, llama_pkg_bin, "rerank", rerank_cmd),
            }

        embed_staged_path = rag_model_pair[0] if rag_model_pair is not None else None
        rerank_staged_path = rag_model_pair[1] if rag_model_pair is not None else None
        comfy_effective_dir = comfy_install_pair[0] if comfy_install_pair is not None else COMFYUI_DIR
        instance_meta_path = WORK / "instance_meta.json"

        def _write_meta_now() -> Path:
            return write_instance_meta(
                WORK,
                comfy_dir=comfy_effective_dir,
                embed_model_path=embed_staged_path,
                rerank_model_path=rerank_staged_path,
                rag_enabled=LLAMA_RAG_ENABLED,
                comfy_enabled=COMFYUI_ENABLED,
            )

        gateway_runner_pair: Optional[tuple[Path, bool]] = None
        if gateway_enabled():
            gw_script = DEPLOY_DIR / "rag_gateway.py"
            if not gw_script.is_file():
                gw_script = Path(__file__).resolve().parent / "rag_gateway.py"
            if not gw_script.is_file():
                raise SystemExit(f"[boot_g4] FATAL: missing rag_gateway.py (checked {DEPLOY_DIR})")
            gw_py = ensure_gateway_python(python_bin)
            cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
            allowed_hosts_list = [str(x) for x in cfg_obj["server"]["allowed-host"]]
            gateway_runner_pair = write_gateway_runner(
                WORK,
                LOG_DIR,
                gw_py,
                gw_script,
                key_path,
                allowed_hosts_list,
                comfy_key_path=comfy_key_path,
                instance_meta_path=instance_meta_path,
            )

        runners: dict[str, tuple[Path, bool]] = {}
        if "cf" in tunnel_bin:
            runners["cf"] = write_cf_tunnel_runner(WORK, LOG_DIR, tunnel_bin["cf"], find_token())
        if ssh_cfg:
            runners["ssh"] = write_ssh_tunnel_runner(WORK, LOG_DIR, tunnel_bin["ssh"], find_ssh_key(),
                                                    find_ssh_known_hosts(), ssh_cfg)
        use_tmux = _launch_decoupled_services(
            basalt_runner,
            runners,
            args.restart_basalt_only,
            rag_services=rag_services,
            comfy_runner=comfy_runner_pair,
            audio_runner=audio_runner_pair,
            gateway_runner=gateway_runner_pair,
            instance_meta_writer=_write_meta_now,
        )
        ready_timeout = int(os.environ.get("BASALT_READY_TIMEOUT", "300"))
        wait_for_health(
            use_tmux=use_tmux,
            timeout_sec=ready_timeout,
            check_rag=LLAMA_RAG_ENABLED,
            check_comfy=COMFYUI_ENABLED,
            check_audio=AUDIO_ENABLED,
        )
        write_boot_ready(WORK, BOOT_NONCE, mode, endpoint_url, ssh_cfg)
        print_access_block(mode, endpoint_url, ssh_cfg)
        return 0
    finally:
        try:
            fcntl.flock(_lock_fh.fileno(), fcntl.LOCK_UN)
            _lock_fh.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"[boot_g4] FATAL: {exc}", flush=True)
        raise SystemExit(1) from exc
