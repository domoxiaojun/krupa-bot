#!/usr/bin/env python3
"""Standalone on-demand Qwen3-ASR + Qwen3-TTS microservice for Colab G4.

Design goals:
- 0 MiB VRAM at boot and while idle: this supervisor stays pure Python stdlib
  and never imports torch or CUDA.
- Isolated GPU worker subprocesses:
    * ASR worker runs in `/opt/envs/qwen-asr/bin/python` (`qwen-asr`)
    * TTS worker runs in `/opt/envs/qwen-tts/bin/python` (`qwen-tts`)
  Because `qwen-asr` and `qwen-tts` pin different `transformers` patch versions,
  separate venvs avoid dependency conflicts while both inherit Colab's system
  CUDA sm_120 PyTorch via `--system-site-packages`.
- Strict single-active-worker serialization + explicit state machine
  (`idle`, `loading`, `ready`, `busy`, `stopping`, `failed`):
  at most one GPU worker runs at a time; switching roles, hitting idle timeout
  (`--idle-unload-sec`, default 120s), or calling `POST /free` terminates the
  worker cleanly (SIGTERM -> grace wait -> SIGKILL) so CUDA context & VRAM
  return to the driver.
- Dedicated JSON-RPC control pipe (fd 3 -> worker stdout kept purely for logs
  or redirected to stderr) so third-party library prints never corrupt protocol
  frames.
- OpenAI-compatible HTTP surface on loopback (`127.0.0.1:18063` by default):
    * `GET  /health`
    * `GET  /status`
    * `POST /free`
    * `GET  /v1/audio/voices`
    * `POST /v1/audio/speech`         (JSON or multipart; CustomVoice, VoiceClone, VoiceDesign)
    * `POST /v1/audio/transcriptions` (multipart or JSON; Qwen3-ASR)
    * `POST /v1/audio/translations`   (explicit HTTP 501; Qwen3-ASR is transcription-only)

Residency modes (`--residency`):
    * `ondemand` (default): 0 MiB VRAM while idle; spawns one GPU worker on
      request, switches roles by stopping the previous worker, and terminates
      it after `--idle-unload-sec` seconds.
    * `resident`: pre-warms all configured models at startup and keeps their
      workers loaded simultaneously in VRAM (0s cold start, no idle unload).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hmac
import json
import math
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Constants & Model Catalog
# ---------------------------------------------------------------------------

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18063
DEFAULT_IDLE_UNLOAD_SEC = 120
DEFAULT_REQUEST_TIMEOUT_SEC = 300
DEFAULT_LOAD_TIMEOUT_SEC = 180
DEFAULT_MIN_FREE_VRAM_MIB = 4608  # NVML/nvidia-smi preflight admission guard
MAX_AUDIO_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB
MAX_REF_AUDIO_BYTES = 20 * 1024 * 1024     # 20 MiB
MAX_TTS_TEXT_CHARS = 8000

# Canonical pack -> model keys mapping (shared with boot_g4.py / rag_gateway.py)
AUDIO_PACK_SPECS: dict[str, dict[str, Any]] = {
    "qwen3-asr": {
        "hf_repo": "Qwen/Qwen3-ASR-1.7B",
        "dir_name": "Qwen3-ASR-1.7B",
        "role": "asr",
        "task": "stt",
        "approx_bytes": 4_400_000_000,
    },
    "qwen3-tts": {
        "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "dir_name": "Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "role": "tts_custom",
        "task": "tts",
        "approx_bytes": 4_500_000_000,
    },
    "qwen3-tts-clone": {
        "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "dir_name": "Qwen3-TTS-12Hz-1.7B-Base",
        "role": "tts_base",
        "task": "tts_clone",
        "approx_bytes": 4_500_000_000,
    },
    "qwen3-tts-design": {
        "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "dir_name": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "role": "tts_design",
        "task": "tts_design",
        "approx_bytes": 4_500_000_000,
    },
}

AUDIO_PACK_GROUPS: dict[str, tuple[str, ...]] = {
    "standard": ("qwen3-asr", "qwen3-tts", "qwen3-tts-clone"),
    "full": ("qwen3-asr", "qwen3-tts", "qwen3-tts-clone", "qwen3-tts-design"),
    "asr": ("qwen3-asr",),
    "tts": ("qwen3-tts", "qwen3-tts-clone"),
    "tts_basic": ("qwen3-tts",),
    "tts_design": ("qwen3-tts-design",),
}

# Built-in Qwen3-TTS-12Hz-1.7B-CustomVoice speakers (from official README)
BUILTIN_SPEAKERS: list[dict[str, str]] = [
    {"id": "Vivian", "name": "Vivian", "language": "Chinese", "description": "Bright, slightly edgy young female voice."},
    {"id": "Serena", "name": "Serena", "language": "Chinese", "description": "Warm, gentle young female voice."},
    {"id": "Uncle_Fu", "name": "Uncle_Fu", "language": "Chinese", "description": "Seasoned male voice with a low, mellow timbre."},
    {"id": "Dylan", "name": "Dylan", "language": "Chinese (Beijing)", "description": "Youthful Beijing male voice with a clear, natural timbre."},
    {"id": "Eric", "name": "Eric", "language": "Chinese (Sichuan)", "description": "Lively Chengdu male voice with a slightly husky brightness."},
    {"id": "Ryan", "name": "Ryan", "language": "English", "description": "Dynamic male voice with strong rhythmic drive."},
    {"id": "Aiden", "name": "Aiden", "language": "English", "description": "Sunny American male voice with a clear midrange."},
    {"id": "Ono_Anna", "name": "Ono_Anna", "language": "Japanese", "description": "Playful Japanese female voice with a light, nimble timbre."},
    {"id": "Sohee", "name": "Sohee", "language": "Korean", "description": "Warm Korean female voice with rich emotion."},
]

BUILTIN_SPEAKER_BY_LOWER: dict[str, str] = {s["id"].lower(): s["id"] for s in BUILTIN_SPEAKERS}

# OpenAI standard voice names mapped to closest Qwen3-TTS built-in speaker
OPENAI_VOICE_ALIASES: dict[str, str] = {
    "alloy": "Vivian",
    "nova": "Serena",
    "shimmer": "Serena",
    "coral": "Vivian",
    "sage": "Serena",
    "echo": "Ryan",
    "fable": "Aiden",
    "onyx": "Uncle_Fu",
    "ash": "Dylan",
    "ballad": "Eric",
    "verse": "Ryan",
    "default": "Vivian",
}

# ISO-639 / common language code -> Qwen3 language name
LANGUAGE_MAP: dict[str, str] = {
    "auto": "Auto",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "zh-hans": "Chinese",
    "zh-hant": "Chinese",
    "chinese": "Chinese",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
    "en": "English",
    "en-us": "English",
    "en-gb": "English",
    "english": "English",
    "ja": "Japanese",
    "jp": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "kr": "Korean",
    "korean": "Korean",
    "de": "German",
    "german": "German",
    "fr": "French",
    "french": "French",
    "ru": "Russian",
    "russian": "Russian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "es": "Spanish",
    "spanish": "Spanish",
    "it": "Italian",
    "italian": "Italian",
}

CONTENT_TYPES: dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "pcm": "audio/pcm",
}


def resolve_audio_packs(raw: str) -> list[str]:
    """Expand pack names (`standard`, `full`, `asr`, `tts`, comma lists) into ordered model IDs."""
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
    return out


def normalize_speaker(raw: Optional[str]) -> str:
    s = (raw or "").strip()
    if not s:
        return "Vivian"
    low = s.lower()
    if low in BUILTIN_SPEAKER_BY_LOWER:
        return BUILTIN_SPEAKER_BY_LOWER[low]
    if low in OPENAI_VOICE_ALIASES:
        return OPENAI_VOICE_ALIASES[low]
    return s


def normalize_language(raw: Optional[str], *, for_asr: bool = False) -> Optional[str]:
    s = (raw or "").strip()
    if not s:
        return None if for_asr else "Auto"
    low = s.lower()
    if low == "auto":
        return None if for_asr else "Auto"
    if low in LANGUAGE_MAP:
        return LANGUAGE_MAP[low]
    return s


_GPU_PROBE_LOCK = threading.Lock()
_GPU_PROBE_CACHE: tuple[float, Optional[dict[str, int]]] = (0.0, None)


def _probe_gpu_memory_mib(*, use_cache: bool = False, cache_ttl_sec: float = 2.0) -> Optional[dict[str, int]]:
    """Query GPU 0 memory via nvidia-smi (best-effort, returns None on CPU/no-GPU)."""
    global _GPU_PROBE_CACHE
    now = time.monotonic()
    if use_cache:
        with _GPU_PROBE_LOCK:
            ts, cached = _GPU_PROBE_CACHE
            if ts > 0 and (now - ts) <= cache_ttl_sec:
                return dict(cached) if isinstance(cached, dict) else cached
    if not shutil.which("nvidia-smi"):
        return None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        line = (proc.stdout or "").strip().splitlines()[0]
        parts = [int(float(x.strip())) for x in line.split(",")]
        if len(parts) >= 3:
            result = {"total_mib": parts[0], "used_mib": parts[1], "free_mib": parts[2]}
            with _GPU_PROBE_LOCK:
                _GPU_PROBE_CACHE = (now, dict(result))
            return result
    except Exception:
        return None
    return None


_FFMPEG_ENCODERS_LOCK = threading.Lock()
_FFMPEG_ENCODERS_CACHE: Optional[set[str]] = None


def _probe_ffmpeg_encoders() -> set[str]:
    """Return supported output formats based on ffmpeg availability (cached per process)."""
    global _FFMPEG_ENCODERS_CACHE
    with _FFMPEG_ENCODERS_LOCK:
        if _FFMPEG_ENCODERS_CACHE is not None:
            return set(_FFMPEG_ENCODERS_CACHE)
    supported = {"wav", "pcm"}
    if not shutil.which("ffmpeg"):
        with _FFMPEG_ENCODERS_LOCK:
            _FFMPEG_ENCODERS_CACHE = set(supported)
        return supported
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = proc.stdout or ""
        if "libmp3lame" in out:
            supported.add("mp3")
        if "libopus" in out or " opus " in out:
            supported.add("opus")
        if " aac " in out:
            supported.add("aac")
        if " flac " in out:
            supported.add("flac")
    except Exception:
        pass
    with _FFMPEG_ENCODERS_LOCK:
        _FFMPEG_ENCODERS_CACHE = set(supported)
    return supported


def convert_wav_to_format(wav_path: Path, fmt: str, speed: float = 1.0) -> tuple[bytes, str]:
    """Convert a WAV file to the requested OpenAI response_format, applying optional speed."""
    fmt_low = (fmt or "mp3").strip().lower()
    if fmt_low not in CONTENT_TYPES:
        raise ValueError(f"Unsupported response_format: {fmt!r}. Supported: {sorted(CONTENT_TYPES)}")
    if (not math.isfinite(speed)) or speed < 0.25 or speed > 4.0:
        raise ValueError(f"speed must be in [0.25, 4.0], got {speed}")

    need_speed = abs(speed - 1.0) > 1e-3
    if fmt_low == "wav" and not need_speed:
        return wav_path.read_bytes(), CONTENT_TYPES["wav"]

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if fmt_low == "wav":
            return wav_path.read_bytes(), CONTENT_TYPES["wav"]
        raise RuntimeError(f"ffmpeg is required to encode {fmt_low}")

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav_path)]
    if need_speed:
        # Chain atempo filters if speed < 0.5 or > 2.0
        factors: list[float] = []
        rem = speed
        while rem > 2.0:
            factors.append(2.0)
            rem /= 2.0
        while rem < 0.5:
            factors.append(0.5)
            rem /= 0.5
        factors.append(rem)
        af = ",".join(f"atempo={f:.4f}" for f in factors)
        cmd.extend(["-filter:a", af])

    if fmt_low == "wav":
        cmd.extend(["-f", "wav", "pipe:1"])
    elif fmt_low == "mp3":
        cmd.extend(["-c:a", "libmp3lame", "-q:a", "2", "-f", "mp3", "pipe:1"])
    elif fmt_low == "opus":
        cmd.extend(["-c:a", "libopus", "-b:a", "96k", "-f", "ogg", "pipe:1"])
    elif fmt_low == "aac":
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-f", "adts", "pipe:1"])
    elif fmt_low == "flac":
        cmd.extend(["-c:a", "flac", "-f", "flac", "pipe:1"])
    elif fmt_low == "pcm":
        cmd.extend(["-f", "s16le", "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", "pipe:1"])

    proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg encode to {fmt_low} failed: {err[:300]}")
    return proc.stdout, CONTENT_TYPES[fmt_low]


def _is_16k_mono_pcm16_wav(path: Path) -> bool:
    """Fast header check to skip ffmpeg transcoding when input is already 16kHz mono 16-bit PCM WAV."""
    import wave

    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == 16000
                and wf.getcomptype() == "NONE"
                and wf.getnframes() > 0
            )
    except Exception:
        return False


def normalize_input_audio_to_wav(raw_bytes: bytes, filename: str, out_dir: Path) -> Path:
    """Save uploaded audio and convert to 16kHz mono WAV via ffmpeg if needed."""
    ext = Path(filename or "audio.wav").suffix.lower() or ".wav"
    if not re.match(r"^\.[a-z0-9]{1,8}$", ext):
        ext = ".bin"
    src_path = out_dir / f"in_{uuid.uuid4().hex[:8]}{ext}"
    src_path.write_bytes(raw_bytes)
    if ext == ".wav" and _is_16k_mono_pcm16_wav(src_path):
        return src_path
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return src_path
    wav_path = out_dir / f"norm_{uuid.uuid4().hex[:8]}.wav"
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src_path),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(wav_path),
        ],
        capture_output=True,
        timeout=60,
        check=False,
    )
    if proc.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 44:
        try:
            src_path.unlink(missing_ok=True)
        except OSError:
            pass
        return wav_path
    # Fallback to original if ffmpeg could not transcode (e.g. minimal test wav)
    return src_path


# ---------------------------------------------------------------------------
# Worker Subprocess Entrypoint (--worker-role ...)
# ---------------------------------------------------------------------------
# Runs inside the role-specific venv (/opt/envs/qwen-asr or /opt/envs/qwen-tts).
# Protocol: newline-delimited JSON on stdin; newline-delimited JSON responses on
# dedicated control fd (env AUDIO_CTRL_FD, fallback stdout). Standard stdout is
# redirected to stderr when AUDIO_CTRL_FD is set so third-party prints never
# corrupt JSON-RPC frames.

def _is_cuda_or_oom_error_text(msg: str) -> bool:
    low = (msg or "").lower()
    return any(
        tok in low
        for tok in (
            "cuda out of memory",
            "out of memory",
            "cublas",
            "cudnn",
            "cuda error",
            "device-side assert",
            "illegal memory access",
            "ecc error",
            "nccl",
            "acceleratorerror",
        )
    )


def _is_fatal_gpu_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name or "cudaerror" in name or "acceleratorerror" in name:
        return True
    return _is_cuda_or_oom_error_text(str(exc))


def _to_wav_array(wav: Any) -> Any:
    """Convert torch.Tensor waveforms (if any) into numpy arrays accepted by soundfile.write."""
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()
    elif hasattr(wav, "cpu"):
        wav = wav.cpu().numpy()
    return wav


def _run_worker(role: str, model_path: str, device: str, dtype_name: str, fake_mode: bool = False) -> int:
    ctrl_fd = int(os.environ.get("AUDIO_CTRL_FD", "1"))
    if ctrl_fd != 1:
        ctrl_out = os.fdopen(ctrl_fd, "w", encoding="utf-8", buffering=1)
        # Redirect stdout to stderr so noisy library prints stay in logs
        os.dup2(2, 1)
    else:
        ctrl_out = sys.stdout

    def send(obj: dict[str, Any]) -> None:
        ctrl_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        ctrl_out.flush()

    model = None
    load_t0 = time.monotonic()
    try:
        if fake_mode:
            # Deterministic no-GPU worker for self-test / CI verification
            delay_ms = int(os.environ.get("AUDIO_FAKE_LOAD_MS", "20"))
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
            load_ms = int((time.monotonic() - load_t0) * 1000)
            send({"event": "ready", "role": role, "model_path": model_path, "load_ms": load_ms, "fake": True})
        else:
            import torch  # type: ignore

            torch_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
            if role == "asr":
                from qwen_asr import Qwen3ASRModel  # type: ignore

                model = Qwen3ASRModel.from_pretrained(
                    model_path,
                    dtype=torch_dtype,
                    device_map=device,
                    max_inference_batch_size=8,
                    max_new_tokens=2048,
                )
            elif role in ("tts_custom", "tts_base", "tts_design"):
                from qwen_tts import Qwen3TTSModel  # type: ignore

                kwargs: dict[str, Any] = {
                    "device_map": device,
                    "dtype": torch_dtype,
                }
                try:
                    import flash_attn  # type: ignore  # noqa: F401
                    kwargs["attn_implementation"] = "flash_attention_2"
                except Exception:
                    pass
                model = Qwen3TTSModel.from_pretrained(model_path, **kwargs)
            else:
                raise ValueError(f"Unknown worker role: {role}")

            load_ms = int((time.monotonic() - load_t0) * 1000)
            vram = _probe_gpu_memory_mib()
            send({
                "event": "ready",
                "role": role,
                "model_path": model_path,
                "load_ms": load_ms,
                "vram": vram,
            })
    except Exception as exc:
        send({"event": "error", "error": f"load failed ({role}): {exc}"})
        return 1

    # Request loop
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = ""
        try:
            req = json.loads(line)
            req_id = str(req.get("id") or "")
            op = str(req.get("op") or "")
            if op == "ping":
                send({"id": req_id, "ok": True, "role": role})
                continue
            if op == "shutdown":
                send({"id": req_id, "ok": True})
                break

            t0 = time.monotonic()
            if fake_mode:
                fake_err = str(req.get("fake_error") or "").strip().lower()
                if fake_err == "value_error":
                    raise ValueError("invalid fake parameter")
                if fake_err == "oom":
                    raise RuntimeError("CUDA out of memory (fake)")
                if fake_err == "runtime":
                    raise RuntimeError("unexpected fake runtime failure")
                infer_ms = int(os.environ.get("AUDIO_FAKE_INFER_MS", "0"))
                if infer_ms > 0:
                    time.sleep(infer_ms / 1000.0)
                if op == "transcribe":
                    send({
                        "id": req_id,
                        "ok": True,
                        "text": f"[fake-asr] transcribed {Path(req['audio_path']).name}",
                        "language": req.get("language") or "Chinese",
                        "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    })
                elif op in ("tts_custom", "tts_clone", "tts_design"):
                    import struct
                    import wave

                    out_wav = Path(req["output_wav"])
                    sr = 24000
                    n_samples = int(sr * 0.25)
                    with wave.open(str(out_wav), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sr)
                        wf.writeframes(struct.pack("<" + "h" * n_samples, *([0] * n_samples)))
                    send({
                        "id": req_id,
                        "ok": True,
                        "output_wav": str(out_wav),
                        "sample_rate": sr,
                        "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    })
                else:
                    send({"id": req_id, "ok": False, "error": f"unknown op {op}"})
                continue

            # Real GPU inference
            if op == "transcribe":
                audio_path = str(req["audio_path"])
                lang = req.get("language") or None
                results = model.transcribe(audio=audio_path, language=lang)
                first = results[0] if results else None
                text = getattr(first, "text", "") if first is not None else ""
                det_lang = getattr(first, "language", "") if first is not None else ""
                send({
                    "id": req_id,
                    "ok": True,
                    "text": str(text),
                    "language": str(det_lang or lang or ""),
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    "vram": _probe_gpu_memory_mib(),
                })
            elif op == "tts_custom":
                import soundfile as sf  # type: ignore

                text = str(req["text"])
                speaker = str(req.get("speaker") or "Vivian")
                language = str(req.get("language") or "Auto")
                instruct = str(req.get("instruct") or "").strip()
                gen_kwargs: dict[str, Any] = {
                    "text": text,
                    "language": language,
                    "speaker": speaker,
                }
                if instruct:
                    gen_kwargs["instruct"] = instruct
                wavs, sr = model.generate_custom_voice(**gen_kwargs)
                out_wav = Path(req["output_wav"])
                sf.write(str(out_wav), _to_wav_array(wavs[0]), int(sr))
                send({
                    "id": req_id,
                    "ok": True,
                    "output_wav": str(out_wav),
                    "sample_rate": int(sr),
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    "vram": _probe_gpu_memory_mib(),
                })
            elif op == "tts_clone":
                import soundfile as sf  # type: ignore

                text = str(req["text"])
                language = str(req.get("language") or "Auto")
                ref_audio = str(req["ref_audio"])
                ref_text = str(req.get("ref_text") or "").strip()
                x_vec = bool(req.get("x_vector_only_mode", False)) or (not ref_text)
                gen_kwargs = {
                    "text": text,
                    "language": language,
                    "ref_audio": ref_audio,
                    "x_vector_only_mode": x_vec,
                }
                if ref_text:
                    gen_kwargs["ref_text"] = ref_text
                wavs, sr = model.generate_voice_clone(**gen_kwargs)
                out_wav = Path(req["output_wav"])
                sf.write(str(out_wav), _to_wav_array(wavs[0]), int(sr))
                send({
                    "id": req_id,
                    "ok": True,
                    "output_wav": str(out_wav),
                    "sample_rate": int(sr),
                    "x_vector_only_mode": x_vec,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    "vram": _probe_gpu_memory_mib(),
                })
            elif op == "tts_design":
                import soundfile as sf  # type: ignore

                text = str(req["text"])
                language = str(req.get("language") or "Auto")
                instruct = str(req.get("instruct") or "").strip()
                if not instruct:
                    raise ValueError("instruct is required for VoiceDesign model")
                wavs, sr = model.generate_voice_design(
                    text=text,
                    language=language,
                    instruct=instruct,
                )
                out_wav = Path(req["output_wav"])
                sf.write(str(out_wav), _to_wav_array(wavs[0]), int(sr))
                send({
                    "id": req_id,
                    "ok": True,
                    "output_wav": str(out_wav),
                    "sample_rate": int(sr),
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    "vram": _probe_gpu_memory_mib(),
                })
            else:
                send({"id": req_id, "ok": False, "error": f"unsupported op: {op}", "error_type": "value_error", "fatal": False})
        except ValueError as exc:
            if _is_fatal_gpu_error(exc):
                try:
                    import gc
                    gc.collect()
                    if not fake_mode:
                        import torch  # type: ignore
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                except Exception:
                    pass
                send({"id": req_id, "ok": False, "error": str(exc), "error_type": "oom", "fatal": True})
                break
            send({"id": req_id, "ok": False, "error": str(exc), "error_type": "value_error", "fatal": False})
        except Exception as exc:
            is_oom = _is_fatal_gpu_error(exc)
            try:
                import gc
                gc.collect()
                if not fake_mode:
                    import torch  # type: ignore
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            except Exception:
                pass
            send({
                "id": req_id,
                "ok": False,
                "error": str(exc),
                "error_type": "oom" if is_oom else "runtime_error",
                "fatal": True,
            })
            break
    return 0


# ---------------------------------------------------------------------------
# Supervisor Worker Manager (State Machine + Idle Unload)
# ---------------------------------------------------------------------------

class WorkerError(RuntimeError):
    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


class _PipeLineReader:
    """select()-based non-leaking line reader over an OS pipe file descriptor."""

    def __init__(self, fd: int) -> None:
        self._fd: Optional[int] = fd
        self._buf = bytearray()
        self._lock = threading.Lock()

    def readline_timeout(self, timeout_sec: float) -> str:
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return line.decode("utf-8", errors="replace")
            fd = self._fd
            if fd is None:
                if self._buf:
                    rem = bytes(self._buf)
                    self._buf.clear()
                    return rem.decode("utf-8", errors="replace")
                return ""
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"worker timed out after {timeout_sec}s")
            try:
                ready, _, _ = select.select([fd], [], [], min(remaining, 0.25))
            except (OSError, ValueError):
                return ""
            if not ready:
                continue
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                return ""
            if not chunk:
                if self._buf:
                    rem = bytes(self._buf)
                    self._buf.clear()
                    return rem.decode("utf-8", errors="replace")
                return ""
            self._buf.extend(chunk)

    def close(self) -> None:
        with self._lock:
            fd = self._fd
            self._fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


class AudioWorkerManager:
    """Manages GPU worker subprocesses with explicit state machine, per-model locks & idle unload."""

    def __init__(
        self,
        *,
        models_dir: Path,
        enabled_models: list[str],
        asr_python: str,
        tts_python: str,
        idle_unload_sec: int = DEFAULT_IDLE_UNLOAD_SEC,
        request_timeout_sec: int = DEFAULT_REQUEST_TIMEOUT_SEC,
        load_timeout_sec: int = DEFAULT_LOAD_TIMEOUT_SEC,
        min_free_vram_mib: int = DEFAULT_MIN_FREE_VRAM_MIB,
        device: str = "cuda:0",
        dtype_name: str = "bfloat16",
        residency: str = "ondemand",
        fake_mode: bool = False,
    ) -> None:
        self.models_dir = models_dir
        self.enabled_models = list(enabled_models)
        self.asr_python = asr_python
        self.tts_python = tts_python
        self.residency = "resident" if str(residency or "").strip().lower() == "resident" else "ondemand"
        self.idle_unload_sec = 0 if self.residency == "resident" else max(0, int(idle_unload_sec))
        self.request_timeout_sec = max(10, int(request_timeout_sec))
        self.load_timeout_sec = max(15, int(load_timeout_sec))
        self.min_free_vram_mib = max(0, int(min_free_vram_mib))
        self.device = device
        self.dtype_name = dtype_name
        self.fake_mode = fake_mode

        self._mgr_lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._ondemand_lock = threading.Lock()
        self._model_locks: dict[str, threading.Lock] = {mid: threading.Lock() for mid in self.enabled_models}
        self._meta_lock = threading.Lock()
        self._state = "idle"  # idle | loading | ready | busy | stopping | failed
        self._active_role: Optional[str] = None
        self._active_model_id: Optional[str] = None
        self._workers: dict[str, tuple[subprocess.Popen[str], _PipeLineReader]] = {}
        self._busy_models: set[str] = set()
        self._loading_models: set[str] = set()
        self._last_used_mono: float = 0.0
        self._last_error: str = ""
        self._last_vram: Optional[dict[str, int]] = None
        self._warmup_errors: list[str] = []
        self._ready_models: set[str] = set()
        self._resident_ready: bool = self.residency != "resident"
        self._supported_formats = sorted(_probe_ffmpeg_encoders())
        self._stop_event = threading.Event()
        self._reaper_thread = threading.Thread(target=self._idle_reaper_loop, daemon=True)
        self._reaper_thread.start()
        if self.residency == "resident":
            threading.Thread(target=self._warmup_resident_models, daemon=True).start()

    def _get_model_lock(self, model_id: str) -> threading.Lock:
        with self._mgr_lock:
            lk = self._model_locks.get(model_id)
            if lk is None:
                lk = threading.Lock()
                self._model_locks[model_id] = lk
            return lk

    def _recompute_state_locked(self) -> None:
        """Recompute summary _state while holding _meta_lock (caller passes/tracks worker existence)."""
        if self._busy_models:
            self._state = "busy"
        elif self._loading_models:
            self._state = "loading"
        elif self._ready_models:
            self._state = "ready"
        elif self._state != "failed":
            self._state = "idle"

    def close(self) -> None:
        self._stop_event.set()
        with self._mgr_lock:
            items = list(self._workers.items())
            self._workers.clear()
        with self._meta_lock:
            ready_snap = set(self._ready_models)
        # Terminate all workers concurrently so multi-worker shutdown is bounded by one wait cycle.
        for mid, (proc, _reader) in items:
            if proc is not None and proc.poll() is None:
                if mid in ready_snap:
                    try:
                        if proc.stdin:
                            proc.stdin.write(json.dumps({"id": "stop", "op": "shutdown"}) + "\n")
                            proc.stdin.flush()
                    except Exception:
                        pass
                else:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
        for _mid, (proc, reader) in items:
            self._terminate_proc(proc, reader, send_shutdown=False)
        with self._meta_lock:
            self._ready_models.clear()
            self._busy_models.clear()
            self._loading_models.clear()
            self._active_role = None
            self._active_model_id = None
            self._state = "idle"

    def _warmup_resident_models(self) -> None:
        models = self.available_models()
        failures: list[str] = []
        if not models:
            with self._meta_lock:
                self._resident_ready = True
            return

        # Load resident workers serially so VRAM admission checks never suffer concurrent TOCTOU OOM.
        for mid in models:
            if self._stop_event.is_set():
                return
            try:
                with self._get_model_lock(mid):
                    if self._stop_event.is_set():
                        return
                    self._ensure_worker(mid)
            except Exception as exc:  # noqa: BLE001
                if self._stop_event.is_set():
                    return
                print(
                    f"[audio_server] resident warmup skipped/failed for {mid}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                failures.append(f"{mid}: {exc}")
        if self._stop_event.is_set():
            return
        with self._meta_lock:
            if failures:
                self._warmup_errors = failures
                self._last_error = "resident warmup failed: " + "; ".join(failures)[:500]
            self._resident_ready = True

    def available_models(self) -> list[str]:
        """Return enabled models that exist on disk (or all enabled in fake_mode)."""
        out: list[str] = []
        for mid in self.enabled_models:
            spec = AUDIO_PACK_SPECS.get(mid)
            if not spec:
                continue
            if self.fake_mode:
                out.append(mid)
                continue
            local_dir = self.models_dir / spec["dir_name"]
            if local_dir.is_dir() and any(local_dir.iterdir()):
                out.append(mid)
        return out

    def _model_path_for(self, model_id: str) -> str:
        spec = AUDIO_PACK_SPECS[model_id]
        return str(self.models_dir / spec["dir_name"])

    def status_snapshot(self) -> dict[str, Any]:
        avail = self.available_models()
        with self._mgr_lock:
            workers_snap = list(self._workers.items())
        has_workers = any(proc.poll() is None for _mid, (proc, _reader) in workers_snap)
        # Skip forking nvidia-smi when ondemand has zero active GPU workers.
        if self.fake_mode or (self.residency != "resident" and not has_workers):
            vram_now = None
        else:
            vram_now = _probe_gpu_memory_mib(use_cache=True)
        alive_ids = {mid for mid, (proc, _reader) in workers_snap if proc.poll() is None}
        with self._meta_lock:
            idle_for = None
            if self.residency != "resident" and self._active_role and self._last_used_mono > 0 and self._state == "ready":
                idle_for = round(max(0.0, time.monotonic() - self._last_used_mono), 1)
            loaded = [
                mid for mid in self.enabled_models
                if mid in self._ready_models and mid in alive_ids
            ]
            return {
                "ok": True,
                "residency": self.residency,
                "resident_ready": bool(self._resident_ready),
                "resident_warmup_errors": list(self._warmup_errors),
                "state": self._state,
                "active_role": self._active_role,
                "active_model": self._active_model_id,
                "loaded_models": loaded,
                "enabled_models": list(self.enabled_models),
                "available_models": avail,
                "idle_unload_sec": self.idle_unload_sec,
                "idle_for_sec": idle_for,
                "supported_formats": list(self._supported_formats),
                "last_error": self._last_error,
                "last_vram": self._last_vram,
                "vram_now": vram_now,
            }

    def _set_state(self, state: str, *, error: Optional[str] = None) -> None:
        with self._meta_lock:
            self._state = state
            if error is not None:
                self._last_error = error

    def _idle_reaper_loop(self) -> None:
        while not self._stop_event.wait(5.0):
            if self.residency == "resident" or self.idle_unload_sec <= 0:
                continue
            with self._mgr_lock:
                has_workers = bool(self._workers)
            with self._meta_lock:
                should_reap = (
                    self._state == "ready"
                    and has_workers
                    and self._last_used_mono > 0
                    and (time.monotonic() - self._last_used_mono) >= self.idle_unload_sec
                )
            if not should_reap:
                continue
            if self._ondemand_lock.acquire(blocking=False):
                try:
                    with self._mgr_lock:
                        has_workers = bool(self._workers)
                    with self._meta_lock:
                        still_idle = (
                            self._state == "ready"
                            and has_workers
                            and (time.monotonic() - self._last_used_mono) >= self.idle_unload_sec
                        )
                    if still_idle:
                        self._stop_all_workers("idle_timeout")
                finally:
                    self._ondemand_lock.release()

    def free_worker(self, wait_busy: bool = False) -> dict[str, Any]:
        """Unload all active workers. If busy and wait_busy=False, returns conflict."""
        if self.residency != "resident":
            acquired = self._ondemand_lock.acquire(blocking=wait_busy)
            if not acquired:
                raise WorkerError("audio worker is currently busy; retry after active request completes", status_code=409)
            try:
                with self._mgr_lock:
                    prev = list(self._workers.keys())
                self._stop_all_workers("manual_free")
                return {
                    "ok": True,
                    "unloaded": prev[0] if len(prev) == 1 else prev,
                    "state": self._state,
                    "vram_now": None if self.fake_mode else _probe_gpu_memory_mib(),
                }
            finally:
                self._ondemand_lock.release()

        # Resident mode: acquire all model locks in canonical order to prevent deadlocks.
        with self._mgr_lock:
            lock_order = sorted(self._model_locks.keys())
            locks = [self._model_locks[k] for k in lock_order]
        acquired_locks: list[threading.Lock] = []
        try:
            for lk in locks:
                if not lk.acquire(blocking=wait_busy):
                    raise WorkerError("audio worker is currently busy; retry after active request completes", status_code=409)
                acquired_locks.append(lk)
            with self._mgr_lock:
                prev = list(self._workers.keys())
            self._stop_all_workers("manual_free")
            return {
                "ok": True,
                "unloaded": prev[0] if len(prev) == 1 else prev,
                "state": self._state,
                "vram_now": None if self.fake_mode else _probe_gpu_memory_mib(),
            }
        finally:
            for lk in reversed(acquired_locks):
                lk.release()

    def _terminate_proc(
        self, proc: Optional[subprocess.Popen[str]], reader: Any, *, send_shutdown: bool = True
    ) -> None:
        if proc is not None and proc.poll() is None:
            if send_shutdown:
                try:
                    if proc.stdin:
                        proc.stdin.write(json.dumps({"id": "stop", "op": "shutdown"}) + "\n")
                        proc.stdin.flush()
                except Exception:
                    pass
            wait_grace = 0.25 if self.fake_mode else 4.0
            try:
                proc.wait(timeout=wait_grace)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.5 if self.fake_mode else 5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
        if proc is not None and proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass

    def _stop_one_worker(self, model_id: str, reason: str) -> None:
        with self._meta_lock:
            self._ready_models.discard(model_id)
            self._busy_models.discard(model_id)
            self._loading_models.discard(model_id)
        with self._mgr_lock:
            entry = self._workers.pop(model_id, None)
            remaining_keys = list(self._workers.keys())
        if entry is None:
            return
        proc, reader = entry
        self._terminate_proc(proc, reader)
        with self._meta_lock:
            if not remaining_keys:
                self._active_role = None
                self._active_model_id = None
                self._last_used_mono = 0.0
                self._state = "idle"
            elif self._active_model_id == model_id:
                rem = remaining_keys[0]
                self._active_model_id = rem
                self._active_role = AUDIO_PACK_SPECS[rem]["role"]
                self._recompute_state_locked()
            else:
                self._recompute_state_locked()
        print(f"[audio_server] unloaded worker ({model_id}) reason={reason}", file=sys.stderr, flush=True)

    def _stop_all_workers(self, reason: str) -> None:
        with self._mgr_lock:
            mids = list(self._workers.keys())
        if not mids:
            with self._meta_lock:
                self._active_role = None
                self._active_model_id = None
                self._state = "idle"
            return
        self._set_state("stopping")
        for mid in mids:
            self._stop_one_worker(mid, reason)

    def _read_json_line_with_timeout(self, reader: _PipeLineReader, timeout_sec: float) -> dict[str, Any]:
        raw = reader.readline_timeout(timeout_sec).strip()
        if not raw:
            raise EOFError("worker exited unexpectedly")
        return json.loads(raw)

    def _ensure_worker(self, model_id: str) -> tuple[subprocess.Popen[str], _PipeLineReader]:
        if model_id not in self.enabled_models:
            raise WorkerError(f"audio model {model_id!r} is not enabled on this instance", status_code=400)
        spec = AUDIO_PACK_SPECS[model_id]
        role = spec["role"]

        with self._mgr_lock:
            existing = self._workers.get(model_id)
        if existing is not None:
            e_proc, e_reader = existing
            if e_proc.poll() is None:
                with self._meta_lock:
                    self._active_role = role
                    self._active_model_id = model_id
                return e_proc, e_reader
            self._stop_one_worker(model_id, "worker_exited")

        # Serialize GPU worker spawns + VRAM admission checks across models to avoid concurrent TOCTOU OOM.
        with self._load_lock:
            with self._mgr_lock:
                existing = self._workers.get(model_id)
            if existing is not None:
                e_proc, e_reader = existing
                if e_proc.poll() is None:
                    with self._meta_lock:
                        self._active_role = role
                        self._active_model_id = model_id
                    return e_proc, e_reader
                self._stop_one_worker(model_id, "worker_exited")

            # In ondemand mode, stop any other active worker first so VRAM is clean before loading
            if self.residency != "resident":
                with self._mgr_lock:
                    has_other = bool(self._workers)
                if has_other:
                    self._stop_all_workers(f"switch_to_{model_id}")

            # Admission control: verify free VRAM before spawning GPU worker
            if not self.fake_mode and self.min_free_vram_mib > 0:
                vram = _probe_gpu_memory_mib(use_cache=False)
                if vram is not None and vram["free_mib"] < self.min_free_vram_mib:
                    raise WorkerError(
                        f"insufficient GPU VRAM for {model_id}: free={vram['free_mib']} MiB < required={self.min_free_vram_mib} MiB "
                        f"(another GPU workload such as ComfyUI video may be active)",
                        status_code=503,
                    )

            local_dir = self.models_dir / spec["dir_name"]
            if not self.fake_mode and not (local_dir.is_dir() and any(local_dir.iterdir())):
                raise WorkerError(
                    f"model files missing for {model_id}: {local_dir} (pre-download with boot_g4.py or check AUDIO_MODELS_DIR)",
                    status_code=503,
                )

            py_bin = self.asr_python if role == "asr" else self.tts_python
            if self.fake_mode:
                py_bin = sys.executable
            if not Path(py_bin).is_file():
                raise WorkerError(f"worker python interpreter missing: {py_bin}", status_code=503)

            with self._meta_lock:
                self._loading_models.add(model_id)
                self._last_error = ""
                self._recompute_state_locked()

            r_fd, w_fd = os.pipe()
            os.set_inheritable(w_fd, True)
            env = os.environ.copy()
            env["AUDIO_CTRL_FD"] = str(w_fd)
            env["PYTHONUNBUFFERED"] = "1"
            cmd = [
                py_bin,
                str(Path(__file__).resolve()),
                "--worker-role", role,
                "--worker-model-path", self._model_path_for(model_id),
                "--device", self.device,
                "--dtype", self.dtype_name,
            ]
            if self.fake_mode:
                cmd.append("--fake-worker")

            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=sys.stderr,
                    stderr=sys.stderr,
                    text=True,
                    bufsize=1,
                    pass_fds=(w_fd,),
                    env=env,
                )
            except Exception as exc:
                os.close(r_fd)
                os.close(w_fd)
                with self._meta_lock:
                    self._loading_models.discard(model_id)
                    self._state = "failed"
                    self._last_error = str(exc)
                raise WorkerError(f"failed to spawn audio worker: {exc}", status_code=500) from exc
            finally:
                try:
                    os.close(w_fd)
                except OSError:
                    pass

            reader = _PipeLineReader(r_fd)
            with self._mgr_lock:
                if self._stop_event.is_set():
                    self._terminate_proc(proc, reader)
                    with self._meta_lock:
                        self._loading_models.discard(model_id)
                        self._recompute_state_locked()
                    raise WorkerError("audio server shutting down", status_code=503)
                self._workers[model_id] = (proc, reader)

            try:
                hello = self._read_json_line_with_timeout(reader, self.load_timeout_sec)
            except Exception as exc:
                self._stop_one_worker(model_id, "load_failed")
                with self._meta_lock:
                    self._last_error = str(exc)
                    if not self._ready_models:
                        self._state = "failed"
                raise WorkerError(f"audio worker failed to load {model_id}: {exc}", status_code=503) from exc

            if hello.get("event") != "ready":
                err = str(hello.get("error") or f"unexpected worker handshake: {hello}")
                self._stop_one_worker(model_id, "load_error")
                with self._meta_lock:
                    self._last_error = err
                    if not self._ready_models:
                        self._state = "failed"
                raise WorkerError(err, status_code=503)

            with self._meta_lock:
                self._loading_models.discard(model_id)
                self._ready_models.add(model_id)
                self._active_role = role
                self._active_model_id = model_id
                self._last_used_mono = time.monotonic()
                self._last_vram = hello.get("vram")
                self._recompute_state_locked()
            print(
                f"[audio_server] worker ready model={model_id} role={role} residency={self.residency} load_ms={hello.get('load_ms')}",
                file=sys.stderr,
                flush=True,
            )
            return proc, reader

    def _invoke_with_locked_model(self, model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        proc, reader = self._ensure_worker(model_id)
        assert proc.stdin is not None
        req_id = uuid.uuid4().hex[:12]
        req = dict(payload)
        req["id"] = req_id
        with self._meta_lock:
            self._busy_models.add(model_id)
            self._recompute_state_locked()
        try:
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            resp = self._read_json_line_with_timeout(reader, self.request_timeout_sec)
        except Exception as exc:
            self._stop_one_worker(model_id, "request_error")
            with self._meta_lock:
                self._last_error = str(exc)
                if not self._ready_models:
                    self._state = "failed"
            raise WorkerError(
                f"audio worker inference failed: {exc}",
                status_code=504 if isinstance(exc, TimeoutError) else 502,
            ) from exc
        finally:
            with self._meta_lock:
                self._busy_models.discard(model_id)
                self._last_used_mono = time.monotonic()
                self._recompute_state_locked()

        with self._meta_lock:
            if isinstance(resp.get("vram"), dict):
                self._last_vram = resp["vram"]

        if not resp.get("ok"):
            err_msg = str(resp.get("error") or "audio worker returned error")
            err_type = str(resp.get("error_type") or "").strip().lower()
            is_cuda_oom = (err_type == "oom") or _is_cuda_or_oom_error_text(err_msg)
            is_fatal = bool(resp.get("fatal")) or is_cuda_oom
            if is_fatal:
                self._stop_one_worker(model_id, f"worker_fatal_{err_type or 'runtime'}")
                with self._meta_lock:
                    self._last_error = err_msg
                    if not self._ready_models:
                        self._state = "failed"
                raise WorkerError(err_msg, status_code=503 if is_cuda_oom else 500)
            status_code = 400 if err_type in ("", "value_error") else 500
            raise WorkerError(err_msg, status_code=status_code)
        return resp

    def invoke(self, model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.residency == "resident":
            with self._get_model_lock(model_id):
                return self._invoke_with_locked_model(model_id, payload)
        with self._ondemand_lock:
            return self._invoke_with_locked_model(model_id, payload)


# ---------------------------------------------------------------------------
# HTTP Server (OpenAI-compatible /v1/audio/*)
# ---------------------------------------------------------------------------

class QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: Any,
        *,
        max_concurrency: int = 16,
        max_connections: Optional[int] = None,
    ) -> None:
        self._req_sem = threading.BoundedSemaphore(max(1, int(max_concurrency)))
        conn_cap = max_connections if max_connections is not None else max(128, int(max_concurrency) * 8)
        self._conn_sem = threading.BoundedSemaphore(max(1, int(conn_cap)))
        super().__init__(server_address, RequestHandlerClass)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(blocking=False):
            try:
                body = _openai_error("audio server busy (too many open connections)", "server_error")
                resp = (
                    f"HTTP/1.1 503 Service Unavailable\r\n"
                    f"Content-Type: application/json; charset=utf-8\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii") + body
                request.sendall(resp)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def _strip_log_query_strings(text: str) -> str:
    """Strip URL query strings from HTTP request log lines so accidental ?token=... values never leak."""
    return re.sub(r"\?[^\s\"]*", "", text)


def _openai_error(message: str, err_type: str = "invalid_request_error", code: Optional[str] = None) -> bytes:
    body: dict[str, Any] = {"error": {"message": message, "type": err_type}}
    if code:
        body["error"]["code"] = code
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse multipart/form-data into (fields, files={name: (filename, bytes)}) without deprecated cgi."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header + body)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            files[str(name)] = (str(filename), payload)
        else:
            fields[str(name)] = payload.decode("utf-8", errors="replace")
    return fields, files


def _decode_ref_audio_b64(raw: str, out_dir: Path) -> Path:
    s = raw.strip()
    ext = ".wav"
    if s.startswith("data:"):
        header, _, b64_part = s.partition(",")
        if "mpeg" in header or "mp3" in header:
            ext = ".mp3"
        elif "ogg" in header or "opus" in header:
            ext = ".ogg"
        elif "flac" in header:
            ext = ".flac"
        s = b64_part
    data = base64.b64decode(s)
    if not data:
        raise WorkerError("Decoded reference_audio payload is empty", status_code=400)
    if len(data) > MAX_REF_AUDIO_BYTES:
        raise WorkerError(f"reference_audio exceeds {MAX_REF_AUDIO_BYTES // (1024*1024)} MiB limit", status_code=413)
    return normalize_input_audio_to_wav(data, f"ref{ext}", out_dir)


def make_handler_class(manager: AudioWorkerManager, api_key: str) -> type[BaseHTTPRequestHandler]:
    class AudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # Keep strictly > rag_gateway TCPConnector keepalive_timeout (20s) to avoid half-close 502s.
        timeout = 35

        def log_message(self, fmt: str, *args: Any) -> None:
            msg = _strip_log_query_strings(fmt % args)
            print(f"[audio_server] {self.address_string()} {msg}", file=sys.stderr, flush=True)

        def _send_bytes(self, status: int, body: bytes, content_type: str, extra_headers: Optional[dict[str, str]] = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if self.close_connection:
                self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    self.close_connection = True

        def _send_json(self, status: int, obj: Any) -> None:
            self._send_bytes(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = (self.headers.get("Authorization") or "").strip()
            xkey = (self.headers.get("x-api-key") or "").strip()
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if (token and hmac.compare_digest(token, api_key)) or (xkey and hmac.compare_digest(xkey, api_key)):
                return True
            self._drain_body()
            self._send_bytes(401, _openai_error("Unauthorized", "authentication_error"), "application/json; charset=utf-8")
            return False

        def _read_chunked_body(self, max_bytes: int) -> bytes:
            buf = bytearray()
            while True:
                line = self.rfile.readline(65536)
                if not line:
                    self.close_connection = True
                    raise WorkerError("Truncated chunked request body", status_code=400)
                size_part = line.split(b";", 1)[0].strip()
                try:
                    chunk_len = int(size_part, 16)
                except ValueError as exc:
                    self.close_connection = True
                    raise WorkerError("Invalid chunk size in request body", status_code=400) from exc
                if chunk_len < 0:
                    self.close_connection = True
                    raise WorkerError("Invalid chunk size in request body", status_code=400)
                if chunk_len == 0:
                    while True:
                        trailer = self.rfile.readline(65536)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                if len(buf) + chunk_len > max_bytes:
                    self.close_connection = True
                    raise WorkerError(f"Request body exceeds {max_bytes // (1024 * 1024)} MiB limit", status_code=413)
                chunk = self.rfile.read(chunk_len)
                if len(chunk) != chunk_len:
                    self.close_connection = True
                    raise WorkerError("Truncated chunked request body", status_code=400)
                buf.extend(chunk)
                b1 = self.rfile.read(1)
                if b1 == b"\r":
                    if self.rfile.read(1) != b"\n":
                        self.close_connection = True
                        raise WorkerError("Malformed chunk terminator in request body", status_code=400)
                elif b1 != b"\n":
                    self.close_connection = True
                    raise WorkerError("Malformed chunk terminator in request body", status_code=400)
            return bytes(buf)

        def _read_body(self, max_bytes: int) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                return self._read_chunked_body(max_bytes)
            try:
                cl = int(self.headers.get("Content-Length") or "0")
            except ValueError as exc:
                self.close_connection = True
                raise WorkerError("Invalid Content-Length", status_code=400) from exc
            if cl < 0:
                self.close_connection = True
                raise WorkerError("Invalid Content-Length", status_code=400)
            if cl > max_bytes:
                self.close_connection = True
                raise WorkerError(f"Request body exceeds {max_bytes // (1024 * 1024)} MiB limit", status_code=413)
            if cl == 0:
                return b""
            data = self.rfile.read(cl)
            if len(data) != cl:
                self.close_connection = True
                raise WorkerError("Truncated request body", status_code=400)
            return data

        def _drain_body(self) -> None:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                try:
                    self._read_chunked_body(2 * 1024 * 1024)
                except Exception:
                    self.close_connection = True
                return
            try:
                cl = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self.close_connection = True
                return
            if cl <= 0:
                return
            if cl > 2 * 1024 * 1024:
                self.close_connection = True
                return
            try:
                self.rfile.read(cl)
            except OSError:
                self.close_connection = True

        def _acquire_req_slot(self) -> bool:
            req_sem = getattr(self.server, "_req_sem", None)
            if req_sem is None:
                return True
            if req_sem.acquire(blocking=False):
                return True
            self.close_connection = True
            self._send_bytes(
                503,
                _openai_error("audio server busy (too many active concurrent requests)", "server_error"),
                "application/json; charset=utf-8",
            )
            return False

        def _release_req_slot(self) -> None:
            req_sem = getattr(self.server, "_req_sem", None)
            if req_sem is not None:
                req_sem.release()

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path in ("/health", "/v1/health"):
                self._send_json(200, manager.status_snapshot())
                return
            if path == "/status":
                self._send_json(200, manager.status_snapshot())
                return
            if not self._acquire_req_slot():
                return
            try:
                if path == "/v1/audio/voices":
                    if not self._check_auth():
                        return
                    avail = manager.available_models()
                    self._send_json(200, {
                        "object": "list",
                        "voices": BUILTIN_SPEAKERS,
                        "openai_aliases": OPENAI_VOICE_ALIASES,
                        "voice_cloning": "qwen3-tts-clone" in avail,
                        "voice_design": "qwen3-tts-design" in avail,
                        "supported_formats": manager.status_snapshot()["supported_formats"],
                    })
                    return
                self._send_bytes(404, _openai_error(f"Not found: {path}", "not_found_error"), "application/json; charset=utf-8")
            finally:
                self._release_req_slot()

        def do_POST(self) -> None:
            if not self._acquire_req_slot():
                return
            try:
                path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
                if not self._check_auth():
                    return

                if path == "/free":
                    self._drain_body()
                    try:
                        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                        wait_busy = (qs.get("wait") or ["0"])[0].lower() in ("1", "true", "yes")
                        res = manager.free_worker(wait_busy=wait_busy)
                        self._send_json(200, res)
                    except WorkerError as exc:
                        self._send_bytes(exc.status_code, _openai_error(str(exc)), "application/json; charset=utf-8")
                    return

                if path == "/v1/audio/speech":
                    self._handle_speech()
                    return
                if path == "/v1/audio/transcriptions":
                    self._handle_transcribe()
                    return
                if path == "/v1/audio/translations":
                    self._drain_body()
                    self._send_bytes(
                        501,
                        _openai_error(
                            "Qwen3-ASR supports speech transcription (/v1/audio/transcriptions), not direct speech-to-English translation. "
                            "Transcribe with /v1/audio/transcriptions and translate text via /v1/chat/completions.",
                            "not_implemented_error",
                            code="translations_not_supported",
                        ),
                        "application/json; charset=utf-8",
                    )
                    return
                self._drain_body()
                self._send_bytes(404, _openai_error(f"Not found: {path}", "not_found_error"), "application/json; charset=utf-8")
            finally:
                self._release_req_slot()

        def _handle_speech(self) -> None:
            try:
                ctype = (self.headers.get("Content-Type") or "").lower()
                raw = self._read_body(int(MAX_REF_AUDIO_BYTES * 4 / 3) + 4 * 1024 * 1024)
                fields: dict[str, Any] = {}
                files: dict[str, tuple[str, bytes]] = {}
                if "multipart/form-data" in ctype:
                    fields, files = _parse_multipart(self.headers.get("Content-Type") or "", raw)
                else:
                    if not raw:
                        raise WorkerError("Empty JSON body", status_code=400)
                    parsed = json.loads(raw.decode("utf-8"))
                    if not isinstance(parsed, dict):
                        raise WorkerError("JSON body must be an object", status_code=400)
                    fields = parsed

                text = str(fields.get("input") or fields.get("text") or "").strip()
                if not text:
                    raise WorkerError("Missing required field 'input'", status_code=400)
                if len(text) > MAX_TTS_TEXT_CHARS:
                    raise WorkerError(f"input text exceeds {MAX_TTS_TEXT_CHARS} chars limit", status_code=400)

                req_model = str(fields.get("model") or "").strip().lower()
                if req_model.startswith("qwen3-asr") or req_model == "asr":
                    raise WorkerError(
                        f"model {req_model!r} is a speech-to-text model; use /v1/audio/transcriptions",
                        status_code=400,
                    )
                voice = str(fields.get("voice") or fields.get("speaker") or "Vivian").strip()
                instruct = str(fields.get("instructions") or fields.get("instruct") or "").strip()
                language = normalize_language(fields.get("language"), for_asr=False) or "Auto"
                fmt = str(fields.get("response_format") or "mp3").strip().lower()
                speed_raw = fields.get("speed", 1.0)
                try:
                    speed = 1.0 if speed_raw in (None, "") else float(speed_raw)
                except (TypeError, ValueError) as exc:
                    raise WorkerError("speed must be a number", status_code=400) from exc
                if (not math.isfinite(speed)) or speed < 0.25 or speed > 4.0:
                    raise WorkerError(f"speed must be in [0.25, 4.0], got {speed_raw!r}", status_code=400)

                ref_audio_b64 = str(fields.get("reference_audio") or fields.get("ref_audio") or "").strip()
                ref_file = files.get("reference_audio") or files.get("ref_audio")
                ref_text = str(fields.get("reference_text") or fields.get("ref_text") or "").strip()
                has_ref = bool(ref_audio_b64 or ref_file)

                # Route to the right Qwen3-TTS model
                if has_ref or req_model in ("qwen3-tts-clone", "tts-clone", "voice-clone"):
                    if req_model in ("qwen3-tts-design", "tts-design", "voice-design"):
                        raise WorkerError("reference_audio is not supported with qwen3-tts-design", status_code=400)
                    if not has_ref:
                        raise WorkerError("reference_audio (file or base64) is required for voice cloning", status_code=400)
                    target_model = "qwen3-tts-clone"
                    op = "tts_clone"
                elif req_model in ("qwen3-tts-design", "tts-design", "voice-design"):
                    if not instruct:
                        raise WorkerError("instructions is required for qwen3-tts-design", status_code=400)
                    target_model = "qwen3-tts-design"
                    op = "tts_design"
                else:
                    target_model = "qwen3-tts"
                    op = "tts_custom"

                with tempfile.TemporaryDirectory(prefix="qwen_tts_") as tmp:
                    tmp_dir = Path(tmp)
                    out_wav = tmp_dir / "out.wav"
                    worker_payload: dict[str, Any] = {
                        "op": op,
                        "text": text,
                        "language": language,
                        "output_wav": str(out_wav),
                    }
                    if op == "tts_custom":
                        worker_payload["speaker"] = normalize_speaker(voice)
                        if instruct:
                            worker_payload["instruct"] = instruct
                    elif op == "tts_clone":
                        if ref_file:
                            fname, fbytes = ref_file
                            if len(fbytes) > MAX_REF_AUDIO_BYTES:
                                raise WorkerError("reference_audio file too large", status_code=413)
                            ref_path = normalize_input_audio_to_wav(fbytes, fname, tmp_dir)
                        else:
                            ref_path = _decode_ref_audio_b64(ref_audio_b64, tmp_dir)
                        worker_payload["ref_audio"] = str(ref_path)
                        worker_payload["ref_text"] = ref_text
                        xvec_raw = str(fields.get("x_vector_only_mode") or "").strip().lower()
                        worker_payload["x_vector_only_mode"] = (xvec_raw in ("1", "true", "yes")) or (not ref_text)
                    elif op == "tts_design":
                        worker_payload["instruct"] = instruct

                    resp = manager.invoke(target_model, worker_payload)
                    audio_bytes, out_ct = convert_wav_to_format(out_wav, fmt, speed=speed)
                    self._send_bytes(
                        200,
                        audio_bytes,
                        out_ct,
                        extra_headers={
                            "X-Audio-Model": target_model,
                            "X-Audio-Elapsed-Ms": str(resp.get("elapsed_ms", "")),
                        },
                    )
            except WorkerError as exc:
                self._send_bytes(exc.status_code, _openai_error(str(exc)), "application/json; charset=utf-8")
            except ValueError as exc:
                self._send_bytes(400, _openai_error(str(exc)), "application/json; charset=utf-8")
            except Exception as exc:
                self._send_bytes(500, _openai_error(f"TTS internal error: {exc}", "server_error"), "application/json; charset=utf-8")

        def _handle_transcribe(self) -> None:
            try:
                ctype = (self.headers.get("Content-Type") or "").lower()
                raw = self._read_body(int(MAX_AUDIO_UPLOAD_BYTES * 4 / 3) + 4 * 1024 * 1024)
                fields: dict[str, Any] = {}
                files: dict[str, tuple[str, bytes]] = {}
                if "multipart/form-data" in ctype:
                    fields, files = _parse_multipart(self.headers.get("Content-Type") or "", raw)
                else:
                    parsed = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(parsed, dict):
                        raise WorkerError("JSON body must be an object", status_code=400)
                    fields = parsed

                req_model = str(fields.get("model") or "").strip().lower()
                if req_model.startswith("qwen3-tts"):
                    raise WorkerError(
                        f"model {req_model!r} is a text-to-speech model; use /v1/audio/speech",
                        status_code=400,
                    )

                audio_file = files.get("file") or files.get("audio")
                audio_b64 = str(fields.get("audio") or fields.get("file_b64") or "").strip()
                if not audio_file and not audio_b64:
                    raise WorkerError("Missing required audio 'file' (multipart) or 'audio' (base64)", status_code=400)

                lang = normalize_language(fields.get("language"), for_asr=True)
                resp_fmt = str(fields.get("response_format") or "json").strip().lower()
                if resp_fmt not in ("json", "text", "verbose_json"):
                    raise WorkerError(f"Unsupported response_format: {resp_fmt!r} (use json, text, or verbose_json)", status_code=400)

                with tempfile.TemporaryDirectory(prefix="qwen_asr_") as tmp:
                    tmp_dir = Path(tmp)
                    if audio_file:
                        fname, fbytes = audio_file
                        if not fbytes:
                            raise WorkerError("Uploaded audio file is empty", status_code=400)
                        if len(fbytes) > MAX_AUDIO_UPLOAD_BYTES:
                            raise WorkerError(
                                f"audio file exceeds {MAX_AUDIO_UPLOAD_BYTES // (1024 * 1024)} MiB limit",
                                status_code=413,
                            )
                        norm_path = normalize_input_audio_to_wav(fbytes, fname, tmp_dir)
                    else:
                        s = audio_b64.split(",", 1)[1] if audio_b64.startswith("data:") and "," in audio_b64 else audio_b64
                        raw_audio = base64.b64decode(s)
                        if not raw_audio:
                            raise WorkerError("Decoded audio payload is empty", status_code=400)
                        if len(raw_audio) > MAX_AUDIO_UPLOAD_BYTES:
                            raise WorkerError(
                                f"audio exceeds {MAX_AUDIO_UPLOAD_BYTES // (1024 * 1024)} MiB limit",
                                status_code=413,
                            )
                        norm_path = normalize_input_audio_to_wav(raw_audio, "audio.wav", tmp_dir)

                    resp = manager.invoke("qwen3-asr", {
                        "op": "transcribe",
                        "audio_path": str(norm_path),
                        "language": lang,
                    })
                    text = str(resp.get("text") or "")
                    det_lang = str(resp.get("language") or lang or "")
                    if resp_fmt == "text":
                        self._send_bytes(200, text.encode("utf-8"), "text/plain; charset=utf-8")
                    elif resp_fmt == "verbose_json":
                        self._send_json(200, {
                            "task": "transcribe",
                            "language": det_lang,
                            "text": text,
                            "model": "qwen3-asr",
                            "elapsed_ms": resp.get("elapsed_ms"),
                        })
                    else:
                        self._send_json(200, {"text": text})
            except WorkerError as exc:
                self._send_bytes(exc.status_code, _openai_error(str(exc)), "application/json; charset=utf-8")
            except ValueError as exc:
                self._send_bytes(400, _openai_error(str(exc)), "application/json; charset=utf-8")
            except Exception as exc:
                self._send_bytes(500, _openai_error(f"ASR internal error: {exc}", "server_error"), "application/json; charset=utf-8")

    return AudioHandler


# ---------------------------------------------------------------------------
# Self-Test (No GPU required)
# ---------------------------------------------------------------------------

def _run_self_test() -> int:
    import urllib.error
    import urllib.request

    assert resolve_audio_packs("standard") == ["qwen3-asr", "qwen3-tts", "qwen3-tts-clone"]
    assert resolve_audio_packs("full") == ["qwen3-asr", "qwen3-tts", "qwen3-tts-clone", "qwen3-tts-design"]
    assert resolve_audio_packs("asr") == ["qwen3-asr"]
    assert resolve_audio_packs("tts") == ["qwen3-tts", "qwen3-tts-clone"]
    assert normalize_speaker("alloy") == "Vivian"
    assert normalize_speaker("onyx") == "Uncle_Fu"
    assert normalize_speaker("vivian") == "Vivian"
    assert normalize_language("zh", for_asr=False) == "Chinese"
    assert normalize_language("", for_asr=True) is None

    old_load_ms = os.environ.get("AUDIO_FAKE_LOAD_MS")
    os.environ["AUDIO_FAKE_LOAD_MS"] = "0"
    with tempfile.TemporaryDirectory(prefix="audio_selftest_") as td:
        mgr = AudioWorkerManager(
            models_dir=Path(td),
            enabled_models=resolve_audio_packs("full"),
            asr_python=sys.executable,
            tts_python=sys.executable,
            idle_unload_sec=60,
            fake_mode=True,
        )
        server = QuietThreadingHTTPServer(("127.0.0.1", 0), make_handler_class(mgr, api_key="test-key"))
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"
        hdrs = {"Authorization": "Bearer test-key"}

        try:
            # 1. Health & voices
            with urllib.request.urlopen(f"{base}/health") as r:
                h = json.loads(r.read())
                assert h["ok"] and h["state"] == "idle"
                assert "qwen3-asr" in h["available_models"]
            with urllib.request.urlopen(urllib.request.Request(f"{base}/v1/audio/voices", headers=hdrs)) as r:
                v = json.loads(r.read())
                assert len(v["voices"]) == 9 and v["voice_cloning"] is True and v["voice_design"] is True

            # 2. Auth rejection
            try:
                urllib.request.urlopen(f"{base}/v1/audio/voices")
                raise AssertionError("expected 401")
            except urllib.error.HTTPError as e:
                assert e.code == 401

            # 3. TTS CustomVoice (wav)
            req = urllib.request.Request(
                f"{base}/v1/audio/speech",
                data=json.dumps({"model": "qwen3-tts", "voice": "alloy", "input": "你好世界", "response_format": "wav"}).encode(),
                headers={**hdrs, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                wav_bytes = r.read()
                assert wav_bytes[:4] == b"RIFF"
                assert r.headers.get("X-Audio-Model") == "qwen3-tts"

            # 4. TTS VoiceClone (base64 ref_audio)
            b64_ref = base64.b64encode(wav_bytes).decode()
            req = urllib.request.Request(
                f"{base}/v1/audio/speech",
                data=json.dumps({
                    "model": "qwen3-tts-clone",
                    "input": "测试克隆音色",
                    "reference_audio": b64_ref,
                    "reference_text": "你好世界",
                    "response_format": "wav",
                }).encode(),
                headers={**hdrs, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                clone_bytes = r.read()
                assert clone_bytes[:4] == b"RIFF"
                assert r.headers.get("X-Audio-Model") == "qwen3-tts-clone"

            # 5. ASR transcription via multipart/form-data (role switch from tts_base -> asr)
            boundary = "----AudioSelfTestBoundary"
            mp_body = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="model"\r\n\r\nqwen3-asr\r\n'
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="language"\r\n\r\nzh\r\n'
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="response_format"\r\n\r\nverbose_json\r\n'
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
                f"Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
            req = urllib.request.Request(
                f"{base}/v1/audio/transcriptions",
                data=mp_body,
                headers={**hdrs, "Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                asr_res = json.loads(r.read())
                assert "[fake-asr]" in asr_res["text"] and asr_res["language"] == "Chinese"

            # 5b. TTS VoiceDesign
            req = urllib.request.Request(
                f"{base}/v1/audio/speech",
                data=json.dumps({
                    "model": "qwen3-tts-design",
                    "input": "测试自然语言音色设计",
                    "instructions": "Warm calm narrator voice",
                    "response_format": "wav",
                }).encode(),
                headers={**hdrs, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                design_bytes = r.read()
                assert design_bytes[:4] == b"RIFF"
                assert r.headers.get("X-Audio-Model") == "qwen3-tts-design"

            # 5c. /v1/audio/translations returns explicit 501 (Qwen3-ASR is ASR-only)
            try:
                req = urllib.request.Request(
                    f"{base}/v1/audio/translations",
                    data=json.dumps({"audio": b64_ref}).encode(),
                    headers={**hdrs, "Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req)
                raise AssertionError("expected 501")
            except urllib.error.HTTPError as e:
                assert e.code == 501

            # 5d. Multipart TTS speech with reference_audio file (voice clone)
            mp_speech = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="model"\r\n\r\nqwen3-tts-clone\r\n'
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="input"\r\n\r\n多部分表单测试\r\n'
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="reference_text"\r\n\r\n参考原文\r\n'
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="response_format"\r\n\r\nwav\r\n'
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="reference_audio"; filename="ref.wav"\r\n'
                f"Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
            req = urllib.request.Request(
                f"{base}/v1/audio/speech",
                data=mp_speech,
                headers={**hdrs, "Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                assert r.read()[:4] == b"RIFF"
                assert r.headers.get("X-Audio-Model") == "qwen3-tts-clone"

            # 5e. Chunked Transfer-Encoding request (no Content-Length)
            import http.client

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            chunk_payload = json.dumps({
                "model": "qwen3-tts",
                "input": "分块传输测试",
                "response_format": "wav",
            }, ensure_ascii=False).encode("utf-8")
            conn.putrequest("POST", "/v1/audio/speech")
            conn.putheader("Authorization", "Bearer test-key")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()
            conn.send(f"{len(chunk_payload):x}\r\n".encode("ascii") + chunk_payload + b"\r\n0\r\n\r\n")
            chunk_resp = conn.getresponse()
            assert chunk_resp.status == 200 and chunk_resp.read()[:4] == b"RIFF"
            conn.close()

            # 5f. Cross-role model mismatch returns 400
            try:
                req = urllib.request.Request(
                    f"{base}/v1/audio/speech",
                    data=json.dumps({"model": "qwen3-asr", "input": "错误模型"}).encode(),
                    headers={**hdrs, "Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req)
                raise AssertionError("expected 400 for qwen3-asr on /speech")
            except urllib.error.HTTPError as e:
                assert e.code == 400

            # 6. Manual /free requires auth and returns state to idle
            try:
                urllib.request.urlopen(urllib.request.Request(f"{base}/free", data=b"{}", method="POST"))
                raise AssertionError("expected 401 on unauthenticated /free")
            except urllib.error.HTTPError as e:
                assert e.code == 401
            req = urllib.request.Request(f"{base}/free", data=b"{}", headers=hdrs, method="POST")
            with urllib.request.urlopen(req) as r:
                fr = json.loads(r.read())
                assert fr["ok"] and fr["state"] == "idle"
            assert _strip_log_query_strings('"POST /free?token=secret123&wait=1 HTTP/1.1" 200 -') == '"POST /free HTTP/1.1" 200 -'

            # 6b. HTTP/1.1 keep-alive + body-drain protocol tests on a single connection
            import http.client
            import socket

            ka = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            # 401 with request body must drain so next keep-alive request parses cleanly
            ka.request("POST", "/v1/audio/speech", body=b'{"input":"unauth"}', headers={"Content-Type": "application/json"})
            r401 = ka.getresponse()
            r401.read()
            assert r401.status == 401
            ka.request("GET", "/v1/audio/voices", headers=hdrs)
            rv = ka.getresponse()
            assert rv.status == 200 and json.loads(rv.read())["voice_cloning"] is True
            # 501 translations with body must drain
            ka.request("POST", "/v1/audio/translations", body=json.dumps({"audio": b64_ref}), headers={**hdrs, "Content-Type": "application/json"})
            r501 = ka.getresponse()
            r501.read()
            assert r501.status == 501
            ka.request("GET", "/health")
            rh = ka.getresponse()
            assert rh.status == 200 and json.loads(rh.read())["ok"] is True
            ka.close()
            # chunked POST followed by keep-alive GET on same connection
            ka2 = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            chunk_payload2 = json.dumps({"model": "qwen3-tts", "input": "长连接分块", "response_format": "wav"}).encode("utf-8")
            ka2.putrequest("POST", "/v1/audio/speech")
            ka2.putheader("Authorization", "Bearer test-key")
            ka2.putheader("Content-Type", "application/json")
            ka2.putheader("Transfer-Encoding", "chunked")
            ka2.endheaders()
            ka2.send(f"{len(chunk_payload2):x}\r\n".encode("ascii") + chunk_payload2 + b"\r\n0\r\n\r\n")
            rkc = ka2.getresponse()
            assert rkc.status == 200 and rkc.read()[:4] == b"RIFF"
            ka2.request("GET", "/health")
            rkh = ka2.getresponse()
            assert rkh.status == 200 and json.loads(rkh.read())["ok"] is True
            ka2.close()
            # oversized Content-Length immediately returns 413 and closes connection
            ka3 = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            ka3.putrequest("POST", "/v1/audio/speech")
            ka3.putheader("Authorization", "Bearer test-key")
            ka3.putheader("Content-Type", "application/json")
            ka3.putheader("Content-Length", "999999999")
            ka3.endheaders()
            r413 = ka3.getresponse()
            r413.read()
            assert r413.status == 413
            ka3.close()
            # invalid chunk size returns 400 and closes connection
            raw_s = socket.create_connection(("127.0.0.1", port), timeout=5)
            raw_s.sendall(
                (
                    "POST /v1/audio/speech HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    "Authorization: Bearer test-key\r\n"
                    "Content-Type: application/json\r\n"
                    "Transfer-Encoding: chunked\r\n\r\n"
                    "ZZZ\r\n"
                ).encode("ascii")
            )
            bad_chunk_resp = raw_s.recv(4096)
            raw_s.close()
            assert b"400" in bad_chunk_resp
            # Expect: 100-continue handshake
            exp_s = socket.create_connection(("127.0.0.1", port), timeout=5)
            exp_body = json.dumps({"model": "qwen3-tts", "input": "100继续", "response_format": "wav"}).encode("utf-8")
            exp_head = (
                "POST /v1/audio/speech HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Authorization: Bearer test-key\r\n"
                "Content-Type: application/json\r\n"
                "Expect: 100-continue\r\n"
                f"Content-Length: {len(exp_body)}\r\n\r\n"
            ).encode("ascii")
            exp_s.sendall(exp_head)
            cont = exp_s.recv(4096)
            assert b"100 Continue" in cont
            exp_s.sendall(exp_body)
            final = b""
            while b"200 OK" not in final:
                part = exp_s.recv(4096)
                if not part:
                    break
                final += part
            assert b"200 OK" in final
            exp_s.close()

            # 6c. 20 idle keep-alive connections (> max_concurrency=16) must NOT starve subsequent requests.
            idle_conns: list[http.client.HTTPConnection] = []
            try:
                for _ in range(20):
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                    c.request("GET", "/v1/audio/voices", headers=hdrs)
                    cr = c.getresponse()
                    cr.read()
                    assert cr.status == 200
                    idle_conns.append(c)
                # While all 20 keep-alive connections sit idle, a 21st connection succeeds immediately.
                c21 = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                c21.request(
                    "POST",
                    "/v1/audio/speech",
                    body=json.dumps({"model": "qwen3-tts", "input": "并发空闲长连接测试", "response_format": "wav"}).encode(),
                    headers={**hdrs, "Content-Type": "application/json"},
                )
                r21 = c21.getresponse()
                assert r21.status == 200 and r21.read()[:4] == b"RIFF"
                c21.close()
            finally:
                for c in idle_conns:
                    c.close()

            # 6d. Truncated Content-Length body returns 400 and closes connection.
            trunc_s = socket.create_connection(("127.0.0.1", port), timeout=5)
            trunc_s.sendall(
                (
                    "POST /v1/audio/speech HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    "Authorization: Bearer test-key\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: 500\r\n\r\n"
                    '{"input":"short"}'
                ).encode("ascii")
            )
            trunc_s.shutdown(socket.SHUT_WR)
            trunc_resp = trunc_s.recv(4096)
            trunc_s.close()
            assert b"400" in trunc_resp, trunc_resp

            # 6e. Base64 transcribe with empty decoded bytes returns 400.
            try:
                req_empty_b64 = urllib.request.Request(
                    f"{base}/v1/audio/transcriptions",
                    data=json.dumps({"audio": "data:audio/wav;base64,"}).encode(),
                    headers={**hdrs, "Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req_empty_b64)
                raise AssertionError("expected 400 for empty decoded base64 audio")
            except urllib.error.HTTPError as e:
                assert e.code == 400

            # 6f. speed=0.25 is accepted (lower bound inclusive) while speed=0.24 is rejected.
            req_s024 = urllib.request.Request(
                f"{base}/v1/audio/speech",
                data=json.dumps({"model": "qwen3-tts", "input": "慢速边界", "speed": 0.24, "response_format": "wav"}).encode(),
                headers={**hdrs, "Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req_s024)
                raise AssertionError("expected 400 for speed=0.24")
            except urllib.error.HTTPError as e:
                assert e.code == 400
            if shutil.which("ffmpeg"):
                req_s025 = urllib.request.Request(
                    f"{base}/v1/audio/speech",
                    data=json.dumps({"model": "qwen3-tts", "input": "合法慢速", "speed": 0.25, "response_format": "wav"}).encode(),
                    headers={**hdrs, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_s025) as r:
                    assert r.status == 200 and r.read()[:4] == b"RIFF"

            # 6g. Worker error classification: ValueError -> 400 (worker kept); OOM -> 503 + recycled; runtime -> 500 + recycled.
            mgr.invoke("qwen3-tts", {"op": "ping"})
            pid_before = mgr._workers["qwen3-tts"][0].pid
            try:
                mgr.invoke("qwen3-tts", {"op": "tts_custom", "fake_error": "value_error"})
                raise AssertionError("expected WorkerError 400")
            except WorkerError as we:
                assert we.status_code == 400
            assert "qwen3-tts" in mgr._workers and mgr._workers["qwen3-tts"][0].pid == pid_before

            try:
                mgr.invoke("qwen3-tts", {"op": "tts_custom", "fake_error": "oom"})
                raise AssertionError("expected WorkerError 503")
            except WorkerError as we:
                assert we.status_code == 503
            assert "qwen3-tts" not in mgr._workers

            # Next request respawns a fresh healthy worker automatically.
            mgr.invoke("qwen3-tts", {"op": "ping"})
            pid_after_oom = mgr._workers["qwen3-tts"][0].pid
            assert pid_after_oom != pid_before

            try:
                mgr.invoke("qwen3-tts", {"op": "tts_custom", "fake_error": "runtime"})
                raise AssertionError("expected WorkerError 500")
            except WorkerError as we:
                assert we.status_code == 500
            assert "qwen3-tts" not in mgr._workers
        finally:
            server.shutdown()
            mgr.close()

        # 7. Resident mode keeps multiple workers loaded simultaneously, pre-warms in parallel,
        #    and runs ASR + TTS concurrently without cross-model lock contention.
        old_infer = os.environ.get("AUDIO_FAKE_INFER_MS")
        os.environ["AUDIO_FAKE_INFER_MS"] = "80"
        res_mgr = AudioWorkerManager(
            models_dir=Path(td),
            enabled_models=["qwen3-asr", "qwen3-tts"],
            asr_python=sys.executable,
            tts_python=sys.executable,
            residency="resident",
            fake_mode=True,
        )
        try:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                snap = res_mgr.status_snapshot()
                if snap["resident_ready"] and set(snap["loaded_models"]) == {"qwen3-asr", "qwen3-tts"}:
                    break
                time.sleep(0.02)
            snap = res_mgr.status_snapshot()
            assert snap["residency"] == "resident"
            assert snap["resident_ready"] is True
            assert snap["idle_unload_sec"] == 0
            assert set(snap["loaded_models"]) == {"qwen3-asr", "qwen3-tts"}

            # Verify concurrent ASR + TTS inference finishes faster than serialized 2 * 80ms.
            t_conc = time.monotonic()
            out_wav_conc = Path(td) / "conc_tts.wav"
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as cpool:
                f_asr = cpool.submit(
                    res_mgr.invoke,
                    "qwen3-asr",
                    {"op": "transcribe", "audio_path": str(Path(td) / "in.wav"), "language": "Chinese"},
                )
                f_tts = cpool.submit(
                    res_mgr.invoke,
                    "qwen3-tts",
                    {"op": "tts_custom", "text": "hello", "speaker": "Vivian", "language": "English", "output_wav": str(out_wav_conc)},
                )
                r_asr = f_asr.result()
                r_tts = f_tts.result()
            dt_conc = time.monotonic() - t_conc
            assert r_asr["ok"] and r_tts["ok"] and out_wav_conc.is_file()
            assert dt_conc < 0.14, f"expected concurrent ASR+TTS in resident mode (<0.14s), took {dt_conc:.3f}s"

            fr = res_mgr.free_worker(wait_busy=True)
            assert fr["ok"] and fr["state"] == "idle"
        finally:
            res_mgr.close()
            if old_infer is None:
                os.environ.pop("AUDIO_FAKE_INFER_MS", None)
            else:
                os.environ["AUDIO_FAKE_INFER_MS"] = old_infer

        # 8. Bounded shutdown while a slow resident warmup is in flight (must not hang)
        old_delay = os.environ.get("AUDIO_FAKE_LOAD_MS")
        slow_ms = os.environ.get("AUDIO_SELFTEST_SLOW_LOAD_MS", "350")
        os.environ["AUDIO_FAKE_LOAD_MS"] = slow_ms
        slow_mgr = AudioWorkerManager(
            models_dir=Path(td),
            enabled_models=["qwen3-asr", "qwen3-tts"],
            asr_python=sys.executable,
            tts_python=sys.executable,
            residency="resident",
            fake_mode=True,
        )
        try:
            time.sleep(0.05)
            slow_snap = slow_mgr.status_snapshot()
            assert slow_snap["loaded_models"] == [], slow_snap
            assert slow_snap["resident_ready"] is False, slow_snap
            t_close = time.monotonic()
            slow_mgr.close()
            elapsed = time.monotonic() - t_close
            assert elapsed < 1.5, f"close() blocked too long during warmup: {elapsed:.2f}s"
            assert not slow_mgr._workers
        finally:
            if old_delay is None:
                os.environ.pop("AUDIO_FAKE_LOAD_MS", None)
            else:
                os.environ["AUDIO_FAKE_LOAD_MS"] = old_delay
    if old_load_ms is None:
        os.environ.pop("AUDIO_FAKE_LOAD_MS", None)
    else:
        os.environ["AUDIO_FAKE_LOAD_MS"] = old_load_ms

    print("[audio_server] self-test OK")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="On-demand Qwen3-ASR + Qwen3-TTS microservice")
    ap.add_argument("--self-test", action="store_true", help="Run no-GPU supervisor/worker/HTTP self-test")
    ap.add_argument("--worker-role", default="", help=argparse.SUPPRESS)
    ap.add_argument("--worker-model-path", default="", help=argparse.SUPPRESS)
    ap.add_argument("--fake-worker", action="store_true", help=argparse.SUPPRESS)

    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--models-dir", default="/content/work/audio_models")
    ap.add_argument("--packs", default=os.environ.get("AUDIO_PACKS", "standard"))
    ap.add_argument("--asr-python", default="/opt/envs/qwen-asr/bin/python")
    ap.add_argument("--tts-python", default="/opt/envs/qwen-tts/bin/python")
    ap.add_argument("--idle-unload-sec", type=int, default=int(os.environ.get("AUDIO_IDLE_UNLOAD_SEC", str(DEFAULT_IDLE_UNLOAD_SEC))))
    ap.add_argument("--residency", default=os.environ.get("AUDIO_RESIDENCY", "ondemand"), choices=("ondemand", "resident"))
    ap.add_argument("--min-free-vram-mib", type=int, default=int(os.environ.get("AUDIO_MIN_FREE_VRAM_MIB", str(DEFAULT_MIN_FREE_VRAM_MIB))))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    ap.add_argument("--api-key", default=os.environ.get("BASALT_KEY", ""))
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if args.worker_role:
        return _run_worker(args.worker_role, args.worker_model_path, args.device, args.dtype, fake_mode=args.fake_worker)

    enabled = resolve_audio_packs(args.packs)
    if not enabled:
        print(f"[audio_server] FATAL: no models resolved from --packs={args.packs!r}", file=sys.stderr, flush=True)
        return 2

    mgr = AudioWorkerManager(
        models_dir=Path(args.models_dir),
        enabled_models=enabled,
        asr_python=args.asr_python,
        tts_python=args.tts_python,
        idle_unload_sec=args.idle_unload_sec,
        min_free_vram_mib=args.min_free_vram_mib,
        device=args.device,
        dtype_name=args.dtype,
        residency=args.residency,
    )
    server = QuietThreadingHTTPServer((args.host, args.port), make_handler_class(mgr, api_key=args.api_key))

    def _handle_sig(signum: int, _frame: Any) -> None:
        print(f"[audio_server] received signal {signum}, shutting down...", file=sys.stderr, flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    print(
        f"[audio_server] listening on http://{args.host}:{args.port} "
        f"packs={args.packs} residency={mgr.residency} models={enabled} idle_unload={mgr.idle_unload_sec}s",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        mgr.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
