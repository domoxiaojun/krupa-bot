#!/usr/bin/env python3
"""Colab G4 runtime bootstrapper for Basalt (main >= fc721dec2, v0.7.3+) + multi-tunnel mode (cf | ssh | both).

Features:
  - Hardware fuse verifying RTX PRO 6000 / Blackwell (sm_120)
  - Single-instance flock guard preventing duplicate parallel boots
  - Parallel Basalt `main` (>= fc721dec2, v0.7.3+) source build + HuggingFace hf_xet model download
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
import fcntl
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

WORK = Path(os.environ.get("COLAB_REMOTE_WORK", "/content/work"))
DEPLOY_DIR = Path(os.environ.get("COLAB_REMOTE_DIR", "/content/colab-g4-basalt"))
LOG_DIR = DEPLOY_DIR / "logs"
DRIVE_ROOT = Path("/content/drive/MyDrive")

MODEL_SOURCE = os.environ.get("MODEL_SOURCE", "hf").strip().lower()
MODEL_HF_REPO = os.environ.get(
    "MODEL_HF_REPO", "geoffsym/nokeepai_Qwen4-35B-A3B-Unbound-MXFP8-basalt"
).strip()
MODEL_NAME = os.environ.get("MODEL_NAME", "nokeepai_Qwen4-35B-A3B-Unbound-MXFP8.basalt").strip()
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "qwen4")
BOOT_NONCE = (
    os.environ.get("BOOT_NONCE", "").strip()
    or f"boot-{int(time.time())}-{os.getpid()}"
)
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


MAX_CONTEXT = _parse_positive_int("BASALT_MAX_CONTEXT", 1048576)
KV_DTYPE = os.environ.get("BASALT_KV_DTYPE", "int8")
VISION_MODE = os.environ.get("BASALT_VISION", "dynamic")
PORT = _parse_positive_int("BASALT_PORT", 18060, max_val=65535)

PUBLIC_HOST = os.environ.get("PUBLIC_HOST", "your-domain.example.com")
PUBLIC_URL = os.environ.get("PUBLIC_URL", f"https://{PUBLIC_HOST}")
TUNNEL_MODE = os.environ.get("TUNNEL_MODE", "cf").strip().lower()
ALLOWED_HOSTS_RAW = (
    os.environ.get("ALLOWED_HOSTS", "").strip()
    or f"{PUBLIC_HOST},127.0.0.1,localhost"
)

_APT_LOCK = threading.Lock()
_RE_SSH_HOST = re.compile(r"^[A-Za-z0-9._:\[\]-]+$")
_RE_SSH_USER = re.compile(r"^[A-Za-z0-9._-]+$")
_RE_SSH_BIND = re.compile(r"^[A-Za-z0-9._:\[\]*-]+$")

BASALT_REPO = os.environ.get("BASALT_REPO", "https://github.com/jesdga95/basalt")
BASALT_MIN_COMMIT = os.environ.get("BASALT_MIN_COMMIT", "fc721dec2")
BASALT_BUILD_MODE = os.environ.get("BASALT_BUILD_MODE", "auto")  # auto|source|drive-only
BASALT_V071_TGZ = "basalt-v0.7.1-linux-x64.tar.gz"
BASALT_PKG_ITEMS = ("bin", "serve", "tools", "data", "requirements.txt")
CF_BIN_NAME = "cloudflared-linux-amd64"
CF_RELEASE_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/"
    "cloudflared-linux-amd64"
)


def log(msg: str) -> None:
    print(msg, flush=True)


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
        if tunnel_mode == "ssh":
            return ["127.0.0.1", "localhost"]
        return [PUBLIC_HOST, "127.0.0.1", "localhost"]

    hosts = [h.strip() for h in source.split(",") if h.strip()]
    if tunnel_mode == "both" and PUBLIC_HOST and PUBLIC_HOST not in hosts:
        hosts.insert(0, PUBLIC_HOST)
    if tunnel_mode in ("ssh", "both"):
        for req in ("127.0.0.1", "localhost"):
            if req not in hosts:
                hosts.append(req)
    return hosts or (
        ["127.0.0.1", "localhost"]
        if tunnel_mode == "ssh"
        else [PUBLIC_HOST, "127.0.0.1", "localhost"]
    )


def hardware_fuse() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[boot_g4] HARDWARE FUSE: nvidia-smi failed: {exc}") from exc

    if not out:
        raise SystemExit("[boot_g4] HARDWARE FUSE: empty nvidia-smi output")

    line = out.splitlines()[0].strip()
    parts = [p.strip() for p in line.split(",")]
    name = parts[0] if parts else ""
    cap = parts[1] if len(parts) > 1 else ""
    ok = ("6000" in name) or ("Blackwell" in name) or cap.startswith("12")
    log(f"[boot_g4] GPU: name={name!r} compute_cap={cap!r}")
    if not ok:
        raise SystemExit(
            f"[boot_g4] HARDWARE FUSE: expected G4/Blackwell/12.x, got name={name!r} cap={cap!r}"
        )
    return line


def acquire_boot_lock() -> object:
    WORK.mkdir(parents=True, exist_ok=True)
    lock_path = WORK / ".boot_g4.lock"
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("BOOT_ALREADY_IN_PROGRESS: another boot_g4.py holds .boot_g4.lock; exiting")
        raise SystemExit(75)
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


def _ensure_apt_packages(packages: list[str]) -> bool:
    with _APT_LOCK:
        missing = [p for p in packages if shutil.which(p if p != "ninja-build" else "ninja") is None]
        if not missing:
            return True
        log(f"[boot_g4] installing apt packages: {' '.join(missing)}")
        try:
            subprocess.check_call(["apt-get", "update", "-qq"])
            subprocess.check_call(["apt-get", "install", "-y", "-qq", *missing])
            return True
        except Exception as exc:  # noqa: BLE001
            log(f"[boot_g4] WARNING: apt install failed ({exc})")
            return False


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


def _basalt_pkg_complete(pkg_root: Path) -> bool:
    """Verify staged Basalt package contains serve/ and tools/ (model_file.py + tokenizer.py)."""
    if not (pkg_root / "serve").is_dir():
        return False
    tools_dir = pkg_root / "tools"
    if not tools_dir.is_dir():
        return False
    has_mf = (tools_dir / "model_file.py").is_file() or any(tools_dir.rglob("model_file.py"))
    has_tok = (tools_dir / "tokenizer.py").is_file() or any(tools_dir.rglob("tokenizer.py"))
    return has_mf and has_tok


def _atomic_write_targz_to_drive(src_dir: Path, archive_name: str) -> None:
    if not DRIVE_ROOT.is_dir():
        return
    dst_dir = DRIVE_ROOT / "basalt_g4"
    dst_dir.mkdir(parents=True, exist_ok=True)
    local_tmp = WORK / f".{archive_name}.tmp"
    subprocess.check_call(["tar", "-czf", str(local_tmp), "-C", str(src_dir), "."])
    drive_tmp = dst_dir / f".{archive_name}.tmp"
    drive_final = dst_dir / archive_name
    log(f"[boot_g4] caching built Basalt archive atomically to {drive_final}")
    with open(local_tmp, "rb") as fi, open(drive_tmp, "wb") as fo:
        shutil.copyfileobj(fi, fo, length=8 * 1024 * 1024)
        fo.flush()
        os.fsync(fo.fileno())
    os.replace(drive_tmp, drive_final)
    subprocess.run(["sync"], check=False)
    local_tmp.unlink(missing_ok=True)


def _build_basalt_from_source(pkg_dir: Path) -> Path:
    if not _ensure_apt_packages(["git", "cmake", "ninja-build"]):
        raise SystemExit("[boot_g4] git/cmake/ninja-build required to compile basalt main")

    src_dir = WORK / "basalt-src"
    if (src_dir / ".git").is_dir():
        log(f"[boot_g4] updating existing source at {src_dir}")
        subprocess.check_call(["git", "-C", str(src_dir), "fetch", "origin", "main"])
        subprocess.check_call(["git", "-C", str(src_dir), "checkout", "main"])
        subprocess.check_call(["git", "-C", str(src_dir), "reset", "--hard", "origin/main"])
    else:
        if src_dir.exists():
            shutil.rmtree(src_dir)
        log(f"[boot_g4] cloning {BASALT_REPO} -> {src_dir}")
        subprocess.check_call(
            ["git", "clone", "--filter=blob:none", BASALT_REPO, str(src_dir)]
        )

    # Verify commit >= BASALT_MIN_COMMIT (fc721dec2 = v0.7.3: parked KV page-lock, DFlash2 batched CUDA graphs, long-ctx top-k, C=8 deadlock fix)
    rc = subprocess.call(
        ["git", "-C", str(src_dir), "merge-base", "--is-ancestor", BASALT_MIN_COMMIT, "HEAD"]
    )
    if rc != 0:
        raise SystemExit(
            f"[boot_g4] Basalt HEAD is older than required fix commit {BASALT_MIN_COMMIT}"
        )

    sha = subprocess.check_output(
        ["git", "-C", str(src_dir), "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    log(f"[boot_g4] building Basalt main@{sha} (qwen4exp, sm_120)...")
    t0 = time.time()
    subprocess.check_call(
        [
            "cmake", "-S", str(src_dir), "-B", str(src_dir / "build"), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBASALT_MODELS=qwen4exp",
            "-DCMAKE_CUDA_ARCHITECTURES=120",
        ]
    )
    subprocess.check_call(["cmake", "--build", str(src_dir / "build")])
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

    built_bin = _find_basalt_bin_in_pkg(pkg_dir)
    if not built_bin:
        raise SystemExit("[boot_g4] built bin/basalt missing after cmake --build")
    if (src_dir / "tools").is_dir() and not _basalt_pkg_complete(pkg_dir):
        raise SystemExit(
            "[boot_g4] FATAL: staged Basalt package missing serve/ or tools/model_file.py"
        )
    built_bin.chmod(0o755)

    try:
        _atomic_write_targz_to_drive(pkg_dir, f"basalt-main-{sha}-sm120.tar.gz")
    except Exception as exc:  # noqa: BLE001
        log(f"[boot_g4] WARNING: Drive cache write-back failed (non-fatal): {exc}")
    return built_bin


def ensure_basalt_binary(rebuild: bool = False) -> tuple[Path, Path]:
    """Return (basalt_bin, pkg_root). Prefers main >= fc721dec2 (v0.7.3+)."""
    pkg = WORK / "basalt_pkg"
    commit_marker = pkg / ".basalt_commit"

    if (not rebuild) and commit_marker.is_file():
        existing = _find_basalt_bin_in_pkg(pkg)
        commit_val = commit_marker.read_text(encoding="utf-8").strip()
        commit_ok = bool(commit_val)
        src_dir = WORK / "basalt-src"
        if commit_ok and (src_dir / ".git").is_dir() and commit_val != "drive-cached":
            rc = subprocess.call(
                ["git", "-C", str(src_dir), "merge-base", "--is-ancestor", BASALT_MIN_COMMIT, commit_val]
            )
            if rc != 0:
                log(f"[boot_g4] staged Basalt {commit_val} is older than {BASALT_MIN_COMMIT}; rebuilding")
                commit_ok = False
        if existing and commit_ok:
            pkg_root = existing.parent.parent
            src_tools = src_dir / "tools"
            if (
                (not _basalt_pkg_complete(pkg_root))
                and src_tools.is_dir()
                and not (pkg_root / "tools").exists()
            ):
                log(f"[boot_g4] backfilling missing tools/ from {src_tools} -> {pkg_root / 'tools'}")
                shutil.copytree(src_tools, pkg_root / "tools")
            if _basalt_pkg_complete(pkg_root):
                existing.chmod(0o755)
                log(f"[boot_g4] reusing staged Basalt main ({commit_val}): {existing}")
                return existing, pkg_root
            log(
                f"[boot_g4] staged Basalt at {pkg_root} is incomplete "
                "(missing tools/model_file.py); discarding stale package"
            )

    if not rebuild:
        drive_main = locate_drive_file("basalt-main-*-sm120.tar.gz", required=False)
        if drive_main:
            if pkg.exists():
                shutil.rmtree(pkg)
            pkg.mkdir(parents=True, exist_ok=True)
            log(f"[boot_g4] extracting cached Basalt main {drive_main} -> {pkg}")
            subprocess.check_call(["tar", "-xzf", str(drive_main), "-C", str(pkg)])
            b = _find_basalt_bin_in_pkg(pkg)
            if b:
                pkg_root = b.parent.parent
                if _basalt_pkg_complete(pkg_root):
                    b.chmod(0o755)
                    cached_commit = commit_marker.read_text(encoding="utf-8").strip() if commit_marker.is_file() else ""
                    if cached_commit and (WORK / "basalt-src" / ".git").is_dir():
                        rc = subprocess.call(
                            ["git", "-C", str(WORK / "basalt-src"), "merge-base", "--is-ancestor", BASALT_MIN_COMMIT, cached_commit]
                        )
                        if rc != 0:
                            log(f"[boot_g4] Drive archive commit {cached_commit} < {BASALT_MIN_COMMIT}; rebuilding")
                            b = None
                    if b is not None:
                        if not commit_marker.is_file():
                            commit_marker.write_text("drive-cached\n", encoding="utf-8")
                        return b, pkg_root
                else:
                    log(
                        f"[boot_g4] cached archive {drive_main} is missing tools/model_file.py; "
                        "rebuilding from source to refresh cache"
                    )

    if BASALT_BUILD_MODE != "drive-only":
        b = _build_basalt_from_source(pkg)
        return b, b.parent.parent

    if os.environ.get("BASALT_ALLOW_V071_FALLBACK", "0") == "1":
        v071 = locate_drive_file(BASALT_V071_TGZ, required=True)
        assert v071 is not None
        log("[boot_g4] WARNING: falling back to v0.7.1 (known C=8 verify-window deadlock risk!)")
        if pkg.exists():
            shutil.rmtree(pkg)
        pkg.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["tar", "-xzf", str(v071), "-C", str(pkg)])
        b = _find_basalt_bin_in_pkg(pkg)
        if not b:
            raise SystemExit("[boot_g4] bin/basalt missing in v0.7.1 archive")
        b.chmod(0o755)
        return b, b.parent.parent

    raise SystemExit(
        "[boot_g4] No Basalt main archive on Drive and BASALT_BUILD_MODE=drive-only "
        "(refusing unsafe v0.7.1 unless BASALT_ALLOW_V071_FALLBACK=1)"
    )


def ensure_basalt_python(pkg_root: Path) -> str:
    """Pick a Python interpreter with basalt serve dependencies installed."""
    candidates = [
        os.environ.get("BASALT_PYTHON", "").strip(),
        "/opt/envs/basalt/bin/python",
        "/opt/envs/vllm-qwen4/bin/python",
        sys.executable,
    ]
    for cand in candidates:
        if not cand or not Path(cand).is_file():
            continue
        rc = subprocess.call(
            [cand, "-c", "import sys; sys.path.insert(0, '.'); import serve.server"],
            cwd=str(pkg_root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rc == 0:
            log(f"[boot_g4] basalt python ready: {cand}")
            return cand

    req = pkg_root / "requirements.txt"
    if req.is_file():
        uv_bin = shutil.which("uv")
        venv_dir = Path("/opt/envs/basalt")
        venv_py = venv_dir / "bin" / "python"
        if uv_bin:
            if not venv_py.is_file():
                subprocess.run([uv_bin, "venv", str(venv_dir), "--python", "3.12"], check=False)
                if not venv_py.is_file():
                    subprocess.check_call([uv_bin, "venv", str(venv_dir)])
            subprocess.check_call([uv_bin, "pip", "install", "--python", str(venv_py), "-r", str(req)])
            return str(venv_py)
        if not venv_py.is_file():
            subprocess.check_call([sys.executable, "-m", "venv", str(venv_dir)])
        subprocess.check_call([str(venv_py), "-m", "pip", "install", "-q", "-r", str(req)])
        return str(venv_py)
    return sys.executable


def _hf_expected_size(repo: str, filename: str, token: str = "") -> Optional[int]:
    """Query expected byte length from HuggingFace resolve HEAD (X-Linked-Size / Content-Length)."""
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    headers = {"User-Agent": "colab-g4-basalt/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, hdrs, newurl):  # noqa: ARG002
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with opener.open(req, timeout=15) as resp:
            val = resp.headers.get("X-Linked-Size") or resp.headers.get("Content-Length")
            return int(val) if val and val.isdigit() else None
    except urllib.error.HTTPError as exc:
        val = exc.headers.get("X-Linked-Size") if exc.headers else None
        if val and val.isdigit():
            return int(val)
        return None
    except Exception:  # noqa: BLE001
        return None


def _ensure_hf_tooling() -> tuple[Optional[str], str]:
    """Return (hf_cli_path_or_None, python_with_huggingface_hub)."""
    for cand in ("/opt/envs/basalt/bin/hf", "/opt/envs/vllm-qwen4/bin/hf", shutil.which("hf") or ""):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            py_cand = str(Path(cand).parent / "python")
            if Path(py_cand).is_file():
                return cand, py_cand

    for py_cand in (
        os.environ.get("BASALT_PYTHON", "").strip(),
        "/opt/envs/basalt/bin/python",
        "/opt/envs/vllm-qwen4/bin/python",
        sys.executable,
    ):
        if not py_cand or not Path(py_cand).is_file():
            continue
        rc = subprocess.call(
            [py_cand, "-c", "import huggingface_hub, hf_xet"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rc == 0:
            hf_sib = Path(py_cand).parent / "hf"
            return (str(hf_sib) if hf_sib.is_file() else None), py_cand

    venv_dir = Path("/opt/envs/basalt")
    venv_py = venv_dir / "bin" / "python"
    uv_bin = shutil.which("uv")
    log("[boot_g4] installing huggingface_hub[hf_xet] into /opt/envs/basalt")
    if uv_bin:
        if not venv_py.is_file():
            subprocess.run([uv_bin, "venv", str(venv_dir), "--python", "3.12"], check=False)
            if not venv_py.is_file():
                subprocess.check_call([uv_bin, "venv", str(venv_dir)])
        subprocess.check_call(
            [uv_bin, "pip", "install", "--python", str(venv_py), "huggingface_hub[hf_xet]"]
        )
    else:
        if not venv_py.is_file():
            subprocess.check_call([sys.executable, "-m", "venv", str(venv_dir)])
        subprocess.check_call(
            [str(venv_py), "-m", "pip", "install", "-q", "huggingface_hub[hf_xet]"]
        )
    hf_sib = venv_dir / "bin" / "hf"
    return (str(hf_sib) if hf_sib.is_file() else None), str(venv_py)


def _has_incomplete_hf_downloads(work_dir: Path) -> bool:
    cache_dir = work_dir / ".cache"
    if not cache_dir.is_dir():
        return False
    return any(cache_dir.rglob("*.incomplete"))


def download_model_hf() -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    dst = WORK / MODEL_NAME
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    force = os.environ.get("MODEL_FORCE_REDOWNLOAD", "0") == "1"

    expected_size = _hf_expected_size(MODEL_HF_REPO, MODEL_NAME, token=hf_token)
    if dst.is_file() and not force:
        local_sz = dst.stat().st_size
        if expected_size is not None and local_sz == expected_size:
            log(
                f"[boot_g4] HF model already staged ({local_sz / (1024**3):.2f} GiB, "
                "size matches), skipping download"
            )
            return dst
        if (
            expected_size is None
            and local_sz > (1 << 30)
            and not (WORK / f".{MODEL_NAME}.tmp").exists()
            and not _has_incomplete_hf_downloads(WORK)
        ):
            log(
                f"[boot_g4] HF model already staged ({local_sz / (1024**3):.2f} GiB), "
                "skipping download"
            )
            return dst

    hf_cli, hf_py = _ensure_hf_tooling()
    dl_env = os.environ.copy()
    if hf_token:
        dl_env["HF_TOKEN"] = hf_token

    size_hint = f"{expected_size / (1024**3):.2f} GiB" if expected_size else "unknown size"
    log(f"[boot_g4] downloading {MODEL_HF_REPO}/{MODEL_NAME} ({size_hint}) via HuggingFace hf_xet...")
    t0 = time.time()
    if hf_cli:
        subprocess.check_call(
            [hf_cli, "download", MODEL_HF_REPO, MODEL_NAME, "--local-dir", str(WORK)],
            env=dl_env,
        )
    else:
        subprocess.check_call(
            [
                hf_py,
                "-c",
                (
                    "import os; from huggingface_hub import hf_hub_download; "
                    "p = hf_hub_download(repo_id=os.environ['_HF_REPO'], "
                    "filename=os.environ['_HF_FILE'], local_dir=os.environ['_HF_DIR']); "
                    "print('downloaded:', p)"
                ),
            ],
            env={**dl_env, "_HF_REPO": MODEL_HF_REPO, "_HF_FILE": MODEL_NAME, "_HF_DIR": str(WORK)},
        )

    if not dst.is_file() or dst.stat().st_size <= 0:
        raise SystemExit(f"[boot_g4] HF download completed but missing output file: {dst}")

    dt = max(time.time() - t0, 1e-6)
    final_sz = dst.stat().st_size
    if expected_size is not None and final_sz != expected_size:
        raise SystemExit(
            f"[boot_g4] HF download size mismatch for {dst}: got {final_sz}, expected {expected_size}"
        )
    log(
        f"[boot_g4] HF model download done in {dt:.1f}s "
        f"({(final_sz / (1024 * 1024)) / dt:.1f} MiB/s) -> {dst}"
    )
    return dst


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
    if allow_skip_if_present and dst.is_file() and dst.stat().st_size > (1 << 30):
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
                "vision": VISION_MODE,
            }
        ],
        "engine": {"resident-experts": True, "ple-io": "ram"},
        "server": {
            "host": "127.0.0.1",
            "port": PORT,
            "allowed-host": parse_allowed_hosts(allowed_raw, tunnel_mode=tunnel_mode),
        },
    }
    cfg_path = work_dir / "basalt_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    log(f"[boot_g4] wrote {cfg_path} (API key NOT in JSON; allowed-host={cfg['server']['allowed-host']})")
    return cfg_path, key_path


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
            "--python --api-key-file --max-running --drafter --answer-room "
            "--more-samplers --prompt-cache --checkpoint-pool-mib "
            "--prompt-cache-root --prompt-cache-every --conversation-cache-mib "
            "--conversation-cache-slots --conversation-cache-eviction "
            "--request-lines --vision"
        )
    else:
        chunks: list[str] = []
        probe_cmds = [
            [str(basalt_bin), "serve", "--help"],
            [str(basalt_bin), "--help"],
            [str(basalt_bin), "--list-flags"],
        ]
        if python_bin:
            probe_cmds.insert(0, [str(basalt_bin), "serve", "--python", python_bin, "--help"])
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

    flag_values = [
        ("--max-running", os.environ.get("BASALT_MAX_RUNNING", "8")),
        ("--drafter", os.environ.get("BASALT_DRAFTER", "dflash2")),
        ("--answer-room", os.environ.get("BASALT_ANSWER_ROOM", "0")),
        ("--more-samplers", os.environ.get("BASALT_MORE_SAMPLERS", "on")),
        ("--prompt-cache", os.environ.get("BASALT_PROMPT_CACHE", "16")),
        ("--checkpoint-pool-mib", os.environ.get("BASALT_CHECKPOINT_POOL_MIB", "16384")),
        ("--prompt-cache-root", os.environ.get("BASALT_PROMPT_CACHE_ROOT", "512")),
        ("--prompt-cache-every", os.environ.get("BASALT_PROMPT_CACHE_EVERY", "4096")),
        ("--conversation-cache-mib", os.environ.get("BASALT_CONVERSATION_CACHE_MIB", "32768")),
        ("--conversation-cache-slots", os.environ.get("BASALT_CONVERSATION_CACHE_SLOTS", "16")),
        ("--conversation-cache-eviction", os.environ.get("BASALT_CONVERSATION_CACHE_EVICTION", "value")),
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


def write_basalt_runner(
    work_dir: Path,
    log_dir: Path,
    pkg_root: Path,
    basalt_cmd: list[str],
) -> Path:
    basalt_runner = work_dir / "run_basalt.sh"
    quoted_cmd = " ".join(shlex.quote(c) for c in basalt_cmd)
    content = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"cd {shlex.quote(str(pkg_root))}\n"
        f"exec {quoted_cmd} >> {shlex.quote(str(log_dir / 'basalt_server.log'))} 2>&1\n"
    )
    _write_if_changed(basalt_runner, content, mode=0o700)
    return basalt_runner


def write_cf_tunnel_runner(
    work_dir: Path,
    log_dir: Path,
    cf_bin: Path,
    token_path: Path,
) -> tuple[Path, bool]:
    cf_runner = work_dir / "run_cloudflared.sh"
    content = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"TUNNEL_TOKEN=\"$(tr -d '\\r\\n' < {shlex.quote(str(token_path))})\"\n"
        "export TUNNEL_TOKEN\n"
        f"exec {shlex.quote(str(cf_bin))} tunnel --no-autoupdate run "
        f">> {shlex.quote(str(log_dir / 'cloudflared.log'))} 2>&1\n"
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


def _stop_old_basalt() -> None:
    if shutil.which("tmux") and _tmux_has("basalt-server"):
        log("[boot_g4] stopping existing tmux session basalt-server")
        subprocess.run(["tmux", "kill-session", "-t", "basalt-server"], check=False)
    pid_file = LOG_DIR / "basalt_server.pid"
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            os.kill(pid, 15)
        except Exception:  # noqa: BLE001
            pass
    # Also terminate stray serve.server instances so port frees cleanly
    subprocess.run(["pkill", "-TERM", "-f", "serve\\.server"], check=False)
    deadline = time.time() + 45
    while _port_open(PORT) and time.time() < deadline:
        time.sleep(1)
    if _port_open(PORT):
        subprocess.run(["pkill", "-KILL", "-f", "serve\\.server"], check=False)
        time.sleep(1)


def wait_for_handover(use_tmux: bool) -> None:
    if os.environ.get("BASALT_HANDOVER_NONCE") != BOOT_NONCE:
        return
    wait_for_health(use_tmux, int(os.environ.get("BASALT_READY_TIMEOUT", "300")))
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


def _launch_decoupled_services(basalt_runner: Path, runners: dict[str, tuple[Path, bool]],
                               restart_basalt_only: bool) -> bool:
    use_tmux = shutil.which("tmux") is not None or _ensure_apt_packages(["tmux"])
    _stop_old_basalt()
    start_runner("basalt-server", basalt_runner, "basalt_server.pid", use_tmux)
    if not restart_basalt_only:
        wait_for_handover(use_tmux)
        for kind in ("cf", "ssh"):
            if kind not in runners:
                _kill_tunnel_session(kind)
        for kind, (runner, changed) in runners.items():
            ensure_tunnel_runner(kind, runner, changed, use_tmux)
    return use_tmux


def wait_for_health(use_tmux: bool, timeout_sec: int = 300) -> None:
    deadline = time.time() + timeout_sec
    url = f"http://127.0.0.1:{PORT}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                body = resp.read().decode("utf-8", "replace")
                if resp.status == 200:
                    try:
                        data = json.loads(body)
                        if data.get("loaded", True):
                            log(f"[boot_g4] local health ready: {body.strip()}")
                            return
                    except json.JSONDecodeError:
                        log(f"[boot_g4] local health 200: {body.strip()}")
                        return
        except (urllib.error.URLError, OSError):
            pass

        if use_tmux and (not _tmux_has("basalt-server")):
            tail = ""
            srv_log = LOG_DIR / "basalt_server.log"
            if srv_log.is_file():
                tail = "\n".join(srv_log.read_text(errors="replace").splitlines()[-30:])
            raise SystemExit(f"[boot_g4] basalt-server tmux exited early:\n{tail}")
        time.sleep(2)

    raise SystemExit(f"[boot_g4] timed out after {timeout_sec}s waiting for {url}")


def wait_for_tunnel_ready(tunnel_mode: str, timeout_sec: int = 30) -> None:
    if tunnel_mode == "cf":
        cf_log = LOG_DIR / "cloudflared.log"
        deadline = time.time() + 15
        stable_hits = 0
        while time.time() < deadline:
            if _tunnel_alive("cf"):
                tail_err = ""
                if cf_log.is_file():
                    tail_lines = cf_log.read_text(errors="replace").splitlines()[-10:]
                    tail_err = "\n".join(tail_lines).lower()
                if any(
                    bad in tail_err
                    for bad in ("invalid tunnel token", "failed to parse", "unauthorized")
                ):
                    raise SystemExit(
                        "[boot_g4] FATAL: cloudflared rejected tunnel token:\n"
                        + "\n".join(tail_lines)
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
                recent = ssh_log.read_text(errors="replace").splitlines()[-8:]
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
    payload: dict[str, object] = {
        "nonce": nonce,
        "tunnel_mode": tunnel_mode,
        "endpoint_url": endpoint_url,
        "public_url": endpoint_url,
        "alias": MODEL_ALIAS,
        "model": MODEL_NAME,
        "model_source": MODEL_SOURCE,
        "port": PORT,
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
    log("=" * 60)
    log(f"[boot_g4] READY — decoupled basalt-server + {tunnel_sess}")
    log(f"  Tunnel mode:        {tunnel_mode}")
    log(f"  OpenAI Base URL:    {endpoint_url}/v1")
    log(f"  Anthropic Base URL: {endpoint_url}")
    if ssh_cfg:
        log(
            f"  SSH Reverse Tunnel: {ssh_cfg['user']}@{ssh_cfg['host']}:{ssh_cfg['port']} "
            f"({ssh_cfg['bind_addr']}:{ssh_cfg['remote_port']} -> 127.0.0.1:{PORT})"
        )
    log(f"  Model alias:        {MODEL_ALIAS}")
    log(f"  Model source:       {MODEL_SOURCE} ({MODEL_HF_REPO}/{MODEL_NAME})")
    log(f"  Boot nonce:         {BOOT_NONCE}")
    log("  API key:            (from .api_key / local .env)")
    log(f"  Local listen:       127.0.0.1:{PORT}")
    log("=" * 60)


def run_dry_run() -> int:
    mode = validate_tunnel_mode(TUNNEL_MODE)
    ssh_cfg = resolve_ssh_config(dry_run=True) if "ssh" in tunnel_kinds(mode) else None
    endpoint_url = resolve_endpoint_url(mode, ssh_cfg)

    with tempfile.TemporaryDirectory(prefix="boot_g4_dryrun_") as td:
        work_dir = Path(td)
        log_dir = work_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        cfg_path, key_path = write_config_and_key(work_dir, dry_run=True, tunnel_mode=mode)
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

        ready_payload: dict[str, object] = {
            "nonce": BOOT_NONCE,
            "tunnel_mode": mode,
            "endpoint_url": endpoint_url,
            "public_url": endpoint_url,
            "alias": MODEL_ALIAS,
            "model": MODEL_NAME,
            "model_source": MODEL_SOURCE,
            "port": PORT,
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

        assert "--image-remote-only" not in cmd_str, "unexpected --image-remote-only"
        assert "tools" in BASALT_PKG_ITEMS, "BASALT_PKG_ITEMS missing tools"
        pkg_chk = work_dir / "pkg_chk"
        (pkg_chk / "serve").mkdir(parents=True, exist_ok=True)
        assert not _basalt_pkg_complete(pkg_chk), "expected incomplete without tools/"
        (pkg_chk / "tools").mkdir(parents=True, exist_ok=True)
        (pkg_chk / "tools" / "model_file.py").write_text("# placeholder\n", encoding="utf-8")
        assert not _basalt_pkg_complete(pkg_chk), "expected incomplete without tokenizer.py"
        (pkg_chk / "tools" / "tokenizer.py").write_text("# placeholder\n", encoding="utf-8")
        assert _basalt_pkg_complete(pkg_chk), "expected complete with serve/ + tools/model_file.py + tokenizer.py"
        assert "dry-run-placeholder-key" not in cfg_text, "API key leaked into JSON"
        assert "--answer-room 0" in cmd_str
        assert "--more-samplers on" in cmd_str
        expected_flags = [
            ("--max-running", os.environ.get("BASALT_MAX_RUNNING", "8")),
            ("--drafter", os.environ.get("BASALT_DRAFTER", "dflash2")),
            ("--prompt-cache", os.environ.get("BASALT_PROMPT_CACHE", "16")),
            ("--checkpoint-pool-mib", os.environ.get("BASALT_CHECKPOINT_POOL_MIB", "16384")),
            ("--prompt-cache-root", os.environ.get("BASALT_PROMPT_CACHE_ROOT", "512")),
            ("--prompt-cache-every", os.environ.get("BASALT_PROMPT_CACHE_EVERY", "4096")),
            ("--conversation-cache-mib", os.environ.get("BASALT_CONVERSATION_CACHE_MIB", "32768")),
            ("--conversation-cache-slots", os.environ.get("BASALT_CONVERSATION_CACHE_SLOTS", "16")),
            ("--conversation-cache-eviction", os.environ.get("BASALT_CONVERSATION_CACHE_EVICTION", "value")),
            ("--vision", VISION_MODE),
        ]
        for flag, val in expected_flags:
            if val:
                assert f"{flag} {val}" in cmd_str, f"missing {flag} {val} in {cmd_str}"
        assert BOOT_NONCE in ready_text
        assert f'"tunnel_mode": "{mode}"' in ready_text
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
            f"MODEL_SOURCE={MODEL_SOURCE} MODEL_HF_REPO={MODEL_HF_REPO} ==="
        )
        print("=== DRY-RUN .boot_ready ===")
        print(ready_text)
        print("=== DRY-RUN basalt_config.json ===")
        print(cfg_text)
        print("=== DRY-RUN run_basalt.sh ===")
        print(basalt_runner.read_text(encoding="utf-8"))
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

    mode = validate_tunnel_mode(TUNNEL_MODE)
    ssh_cfg = resolve_ssh_config(dry_run=False) if "ssh" in tunnel_kinds(mode) else None
    endpoint_url = resolve_endpoint_url(mode, ssh_cfg)

    log(f"[boot_g4] starting (model_source={MODEL_SOURCE} tunnel_mode={mode} nonce={BOOT_NONCE})")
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
            wait_for_health(use_tmux=False, timeout_sec=6)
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

        rebuild = args.rebuild_basalt or (os.environ.get("BASALT_REBUILD", "0") == "1")

        def _prepare_tunnel_tools() -> dict[str, Path]:
            return {kind: ensure_cloudflared() if kind == "cf" else ensure_ssh_client()
                    for kind in tunnel_kinds(mode)}

        def _fetch_assets(allow_skip: bool) -> dict[str, Path]:
            stage_model(allow_skip_if_present=allow_skip)
            return _prepare_tunnel_tools()

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_bin = pool.submit(ensure_basalt_binary, rebuild)
            f_assets = pool.submit(_fetch_assets, args.restart_basalt_only)
            basalt_bin, pkg_root = f_bin.result()
            tunnel_bin = f_assets.result()

        python_bin = ensure_basalt_python(pkg_root)
        cfg_path, key_path = write_config_and_key(WORK, dry_run=False, tunnel_mode=mode)
        basalt_cmd = discover_basalt_cmd(
            basalt_bin, python_bin, cfg_path, key_path, dry_run=False
        )
        basalt_runner = write_basalt_runner(WORK, LOG_DIR, pkg_root, basalt_cmd)

        runners: dict[str, tuple[Path, bool]] = {}
        if "cf" in tunnel_bin:
            runners["cf"] = write_cf_tunnel_runner(WORK, LOG_DIR, tunnel_bin["cf"], find_token())
        if ssh_cfg:
            runners["ssh"] = write_ssh_tunnel_runner(WORK, LOG_DIR, tunnel_bin["ssh"], find_ssh_key(),
                                                    find_ssh_known_hosts(), ssh_cfg)
        use_tmux = _launch_decoupled_services(basalt_runner, runners, args.restart_basalt_only)
        ready_timeout = int(os.environ.get("BASALT_READY_TIMEOUT", "300"))
        wait_for_health(use_tmux=use_tmux, timeout_sec=ready_timeout)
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
