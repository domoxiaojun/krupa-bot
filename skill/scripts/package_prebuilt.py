#!/usr/bin/env python3
"""Package, verify, and generate manifests for prebuilt Colab G4 (sm_120) Basalt & llama-server archives.

Shared single source of truth used by:
  1. `.github/workflows/build-prebuilt.yml` (cloud CI builds on ubuntu-24.04 + CUDA 13.0)
  2. `ctl_g4.sh export-prebuilt` (one-click export & optional publish from a live Colab G4 instance)

Subcommands:
  pack-basalt   Pack a built Basalt tree (source build or /content/work/basalt_pkg) into a clean tar.gz + meta JSON.
  pack-llama    Pack llama-server + lib*.so* from build/bin or /content/work/llama_pkg/bin into a clean tar.gz + meta JSON.
  manifest      Build prebuilt-manifest.json, SHA256SUMS.txt, and release-notes.md (supports --merge-existing).
  --self-test   Offline self-test verifying archive hygiene, symlink safety, SHA256, and manifest merging.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

BASALT_EXECUTABLES = ("basalt", "basalt-vision", "basalt-device")
BASALT_REQUIRED_BIN = "basalt"
BASALT_OPTIONAL_TOP_FILES = ("pyproject.toml", "uv.lock", "requirements.txt", "LICENSE", "THIRD_PARTY_LICENSES")
BASALT_TREES = ("serve", "tools", "data")
BASALT_SKIP_DIRS = {"__pycache__", "tests", ".venv", ".git", "build", "node_modules"}
BASALT_SKIP_SUFFIXES = (".pyc", ".pyo")

_RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sanitize_token(raw: str, default: str) -> str:
    val = re.sub(r"[^A-Za-z0-9._+-]+", "-", (raw or "").strip()).strip("-.")
    return val or default


def _strip_prebuilt_prefix(raw: str) -> str:
    return re.sub(r"^(?:prebuilt-)+", "", (raw or "").strip(), flags=re.IGNORECASE)


def _detect_basalt_commit(root: Path, explicit: str = "") -> str:
    if explicit.strip():
        return _sanitize_token(_strip_prebuilt_prefix(explicit), "unknown")[:20]
    marker = root / ".basalt_commit"
    if marker.is_file():
        lines = marker.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
        val = lines[0].strip() if lines else ""
        if val:
            return _sanitize_token(_strip_prebuilt_prefix(val), "unknown")[:20]
    if (root / ".git").exists():
        try:
            out = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "--short=10", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            if out:
                return _sanitize_token(_strip_prebuilt_prefix(out), "unknown")[:20]
        except Exception:  # noqa: BLE001
            pass
    return "unknown"


def _detect_basalt_version(root: Path, explicit: str = "") -> str:
    if explicit.strip():
        return explicit.strip()
    cmake = root / "CMakeLists.txt"
    if cmake.is_file():
        m = re.search(r"project\(basalt\s+VERSION\s+([0-9A-Za-z._+-]+)", cmake.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return m.group(1)
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8", errors="ignore"), flags=re.MULTILINE)
        if m:
            return m.group(1)
    return ""


def _add_file_to_tar(tf: tarfile.TarFile, src: Path, arcname: str, *, executable: bool = False) -> None:
    ti = tf.gettarinfo(str(src), arcname=arcname)
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    if not ti.issym():
        ti.mode = 0o755 if executable else 0o644
        with open(src, "rb") as fh:
            tf.addfile(ti, fh)
    else:
        tf.addfile(ti)


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes, *, mode: int = 0o644) -> None:
    import io

    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mtime = int(time.time())
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    ti.mode = mode
    tf.addfile(ti, io.BytesIO(data))


def _locate_basalt_root(root: Path) -> Path:
    root = root.resolve()
    if (root / "bin" / BASALT_REQUIRED_BIN).is_file():
        return root
    for cand in sorted(root.rglob(BASALT_REQUIRED_BIN)):
        if cand.is_file() and cand.parent.name == "bin":
            return cand.parent.parent
    raise SystemExit(f"[package_prebuilt] FATAL: bin/{BASALT_REQUIRED_BIN} not found under {root}")


def _verify_basalt_tree(pkg_root: Path) -> None:
    basalt_bin = pkg_root / "bin" / BASALT_REQUIRED_BIN
    if not basalt_bin.is_file():
        raise SystemExit(f"[package_prebuilt] FATAL: missing {basalt_bin}")
    if not (pkg_root / "serve").is_dir():
        raise SystemExit(f"[package_prebuilt] FATAL: missing serve/ under {pkg_root}")
    tools_dir = pkg_root / "tools"
    if not tools_dir.is_dir():
        raise SystemExit(f"[package_prebuilt] FATAL: missing tools/ under {pkg_root}")
    has_mf = (tools_dir / "model_file.py").is_file() or any(tools_dir.rglob("model_file.py"))
    has_tok = (tools_dir / "tokenizer.py").is_file() or any(tools_dir.rglob("tokenizer.py"))
    if not (has_mf and has_tok):
        raise SystemExit(f"[package_prebuilt] FATAL: tools/ missing model_file.py or tokenizer.py under {pkg_root}")
    if (pkg_root / "serve" / "doctor.py").is_file():
        for req in ("pyproject.toml", "uv.lock"):
            if not (pkg_root / req).is_file():
                raise SystemExit(f"[package_prebuilt] FATAL: serve/doctor.py present but {req} missing under {pkg_root}")


def _normalize_basalt_models(raw: str, default: str = "qwen4exp,museglimmer") -> str:
    tokens = sorted({t.strip().lower() for t in re.split(r"[;,\s]+", raw or "") if t.strip()})
    if not tokens:
        return default
    if "all" in tokens:
        return "all"
    # Preserve canonical qwen4exp-first ordering for readability.
    if "qwen4exp" in tokens:
        tokens = ["qwen4exp"] + [t for t in tokens if t != "qwen4exp"]
    return ",".join(tokens)


def _detect_basalt_models(root: Path, explicit: str = "") -> str:
    if explicit.strip() and explicit.strip().lower() != "auto":
        return _normalize_basalt_models(explicit)
    marker = root / ".basalt_models"
    if marker.is_file():
        lines = marker.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
        val = lines[0].strip() if lines else ""
        if val:
            return _normalize_basalt_models(val)
    # Conservatively assume legacy single-arch qwen4exp when `.basalt_models` is absent.
    return "qwen4exp"


def pack_basalt(
    src_or_pkg: Path,
    out_dir: Path,
    *,
    commit: str = "",
    version: str = "",
    cuda_version: str = "13.0",
    min_driver: int = 580,
    models: str = "auto",
    arch: str = "sm_120",
    meta_out: Optional[Path] = None,
) -> dict[str, Any]:
    pkg_root = _locate_basalt_root(src_or_pkg)
    _verify_basalt_tree(pkg_root)

    commit_id = _detect_basalt_commit(pkg_root, commit)
    ver_str = _detect_basalt_version(pkg_root, version)
    models_norm = _detect_basalt_models(pkg_root, models)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"basalt-main-{commit_id}-{_sanitize_token(arch, 'sm120').replace('_', '')}.tar.gz"
    archive_path = out_dir / archive_name
    tmp_path = out_dir / f".{archive_name}.tmp"

    packed_bins: list[str] = []
    file_count = 0
    try:
        with tarfile.open(tmp_path, "w:gz", compresslevel=6) as tf:
            for bname in BASALT_EXECUTABLES:
                bpath = pkg_root / "bin" / bname
                if bpath.is_file() and not bpath.is_symlink():
                    _add_file_to_tar(tf, bpath, f"bin/{bname}", executable=True)
                    packed_bins.append(bname)
                    file_count += 1

            for fname in BASALT_OPTIONAL_TOP_FILES:
                fpath = pkg_root / fname
                if fpath.is_file() and not fpath.is_symlink():
                    _add_file_to_tar(tf, fpath, fname, executable=False)
                    file_count += 1

            for tree in BASALT_TREES:
                tdir = pkg_root / tree
                if not tdir.is_dir():
                    continue
                for p in sorted(tdir.rglob("*")):
                    if not p.is_file() or p.is_symlink():
                        continue
                    rel = p.relative_to(pkg_root)
                    if any(part in BASALT_SKIP_DIRS for part in rel.parts[:-1]):
                        continue
                    if p.suffix in BASALT_SKIP_SUFFIXES:
                        continue
                    _add_file_to_tar(tf, p, rel.as_posix(), executable=os.access(p, os.X_OK))
                    file_count += 1

            _add_bytes_to_tar(tf, ".basalt_commit", f"{commit_id}\n".encode("utf-8"), mode=0o644)
            file_count += 1
            _add_bytes_to_tar(tf, ".basalt_models", f"{models_norm}\n".encode("utf-8"), mode=0o644)
            file_count += 1
        os.replace(tmp_path, archive_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    meta: dict[str, Any] = {
        "component": "basalt",
        "filename": archive_name,
        "path": str(archive_path.resolve()),
        "sha256": _sha256_file(archive_path),
        "size_bytes": archive_path.stat().st_size,
        "commit": commit_id,
        "version": ver_str,
        "models": models_norm,
        "arch": arch,
        "cuda_version": cuda_version,
        "min_driver": int(min_driver),
        "binaries": packed_bins,
        "file_count": file_count,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if meta_out is not None:
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def _resolve_llama_bin_dir(path: Path) -> Path:
    path = path.resolve()
    if (path / "llama-server").is_file():
        return path
    if (path / "bin" / "llama-server").is_file():
        return path / "bin"
    if (path / "build" / "bin" / "llama-server").is_file():
        return path / "build" / "bin"
    raise SystemExit(f"[package_prebuilt] FATAL: llama-server not found under {path}")


def _detect_llama_commit(root: Path, explicit: str = "") -> str:
    if explicit.strip():
        return _sanitize_token(explicit.strip(), "unknown")[:20]
    for cand in (root / ".llama_commit", root.parent / ".llama_commit"):
        if cand.is_file():
            val = cand.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[0].strip()
            if val:
                return _sanitize_token(val, "unknown")[:20]
    for git_dir in (root, root.parent, root.parent.parent):
        if (git_dir / ".git").exists():
            try:
                out = subprocess.check_output(
                    ["git", "-C", str(git_dir), "rev-parse", "--short=10", "HEAD"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                ).strip()
                if out:
                    return _sanitize_token(out, "unknown")[:20]
            except Exception:  # noqa: BLE001
                pass
    return "unknown"


def _is_llama_runtime_shared_lib(name: str) -> bool:
    return name.startswith("lib") and (".so" in name) and (name.endswith(".so") or ".so." in name)


def pack_llama(
    bin_dir_or_pkg: Path,
    out_dir: Path,
    *,
    commit: str = "",
    cuda_version: str = "13.0",
    min_driver: int = 580,
    arch: str = "sm_120",
    meta_out: Optional[Path] = None,
) -> dict[str, Any]:
    bin_dir = _resolve_llama_bin_dir(bin_dir_or_pkg)
    commit_id = _detect_llama_commit(bin_dir_or_pkg, commit)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"llama-server-main-{commit_id}-{_sanitize_token(arch, 'sm120').replace('_', '')}.tar.gz"
    archive_path = out_dir / archive_name
    tmp_path = out_dir / f".{archive_name}.tmp"

    packed_files: list[str] = []
    try:
        with tarfile.open(tmp_path, "w:gz", compresslevel=6) as tf:
            srv = bin_dir / "llama-server"
            if srv.is_symlink():
                srv = srv.resolve()
            _add_file_to_tar(tf, srv, "bin/llama-server", executable=True)
            packed_files.append("bin/llama-server")

            for ent in sorted(bin_dir.iterdir()):
                if not _is_llama_runtime_shared_lib(ent.name):
                    continue
                if ent.is_symlink():
                    link_target = os.readlink(ent)
                    target_path = (ent.parent / link_target).resolve()
                    if target_path.parent != bin_dir.resolve():
                        # Dereference symlinks pointing outside bin_dir so the archive never escapes dest_dir.
                        if target_path.is_file():
                            _add_file_to_tar(tf, target_path, f"bin/{ent.name}", executable=True)
                            packed_files.append(f"bin/{ent.name}")
                        continue
                    rel_link = target_path.name
                    ti = tarfile.TarInfo(name=f"bin/{ent.name}")
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = rel_link
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = "root"
                    ti.gname = "root"
                    ti.mtime = int(time.time())
                    tf.addfile(ti)
                    packed_files.append(f"bin/{ent.name}")
                elif ent.is_file():
                    _add_file_to_tar(tf, ent, f"bin/{ent.name}", executable=True)
                    packed_files.append(f"bin/{ent.name}")

            _add_bytes_to_tar(tf, ".llama_commit", f"{commit_id}\n".encode("utf-8"), mode=0o644)
        os.replace(tmp_path, archive_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    meta: dict[str, Any] = {
        "component": "llama",
        "filename": archive_name,
        "path": str(archive_path.resolve()),
        "sha256": _sha256_file(archive_path),
        "size_bytes": archive_path.stat().st_size,
        "commit": commit_id,
        "arch": arch,
        "cuda_version": cuda_version,
        "min_driver": int(min_driver),
        "files": packed_files,
        "file_count": len(packed_files) + 1,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if meta_out is not None:
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def _release_asset_url(repo: str, tag: str, filename: str) -> str:
    clean_repo = repo.strip().strip("/")
    clean_tag = tag.strip()
    return f"https://github.com/{clean_repo}/releases/download/{clean_tag}/{filename}"


def _normalize_component_entry(meta: dict[str, Any], repo: str, tag: str) -> dict[str, Any]:
    filename = str(meta.get("filename") or "").strip()
    sha256 = str(meta.get("sha256") or "").strip().lower()
    if not filename or not _RE_SHA256.fullmatch(sha256):
        raise SystemExit(f"[package_prebuilt] FATAL: invalid component metadata: filename={filename!r} sha256={sha256!r}")
    entry: dict[str, Any] = {
        "filename": filename,
        "url": str(meta.get("url") or _release_asset_url(repo, tag, filename)),
        "sha256": sha256,
        "size_bytes": int(meta.get("size_bytes") or 0),
        "commit": str(meta.get("commit") or "unknown"),
        "cuda_version": str(meta.get("cuda_version") or "13.0"),
        "min_driver": int(meta.get("min_driver") or 580),
        "arch": str(meta.get("arch") or "sm_120"),
        "built_at": str(meta.get("built_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
    }
    if meta.get("version"):
        entry["version"] = str(meta["version"])
    if meta.get("models"):
        entry["models"] = str(meta["models"])
    return entry


def build_manifest(
    repo: str,
    tag: str,
    out_dir: Path,
    *,
    basalt_meta: Optional[dict[str, Any]] = None,
    llama_meta: Optional[dict[str, Any]] = None,
    existing_manifest: Optional[dict[str, Any]] = None,
    cuda_version: str = "13.0",
    min_driver: int = 580,
    glibc_version: str = "2.39",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    components: dict[str, dict[str, Any]] = {}
    if isinstance(existing_manifest, dict):
        for key in ("basalt", "llama"):
            prev = existing_manifest.get(key)
            if isinstance(prev, dict) and prev.get("filename") and _RE_SHA256.fullmatch(str(prev.get("sha256", "")).lower()):
                components[key] = dict(prev)

    if basalt_meta is not None:
        components["basalt"] = _normalize_component_entry(basalt_meta, repo, tag)
    if llama_meta is not None:
        components["llama"] = _normalize_component_entry(llama_meta, repo, tag)

    if not components:
        raise SystemExit("[package_prebuilt] FATAL: manifest requires at least one component (basalt or llama)")

    eff_cuda = (
        components.get("basalt", {}).get("cuda_version")
        or components.get("llama", {}).get("cuda_version")
        or cuda_version
    )
    eff_driver = max(
        int(c.get("min_driver") or min_driver)
        for c in components.values()
    )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "repo": repo.strip().strip("/"),
        "release_tag": tag.strip(),
        "os": "linux-x64",
        "arch": "sm_120",
        "cuda_version": str(eff_cuda),
        "min_driver": eff_driver,
        "glibc_version": glibc_version,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for key in ("basalt", "llama"):
        if key in components:
            manifest[key] = components[key]

    manifest_path = out_dir / "prebuilt-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sum_lines = [
        f"{components[k]['sha256']}  {components[k]['filename']}"
        for k in ("basalt", "llama")
        if k in components
    ]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    notes = [
        f"## Colab G4 Prebuilt Binaries (`{tag}` / `sm_120` / CUDA `{eff_cuda}`)",
        "",
        f"- **Updated**: `{manifest['updated_at']}`",
        f"- **Target**: `linux-x64`, `sm_120` (NVIDIA RTX PRO 6000 Blackwell), `CUDA {eff_cuda}`, `Driver >= {eff_driver}`",
        "",
        "### Components",
        "",
    ]
    if "basalt" in components:
        b = components["basalt"]
        size_mib = b["size_bytes"] / (1024 * 1024)
        ver_part = f" `v{b['version']}`" if b.get("version") else ""
        notes.append(
            f"- **Basalt**{ver_part} (`commit={b['commit']}`, `models={b.get('models', 'qwen4exp')}`, `{size_mib:.1f} MiB`): "
            f"`{b['filename']}` (SHA256: `{b['sha256']}`)"
        )
    if "llama" in components:
        l_entry = components["llama"]
        size_mib = l_entry["size_bytes"] / (1024 * 1024)
        notes.append(
            f"- **llama-server** (`commit={l_entry['commit']}`, `{size_mib:.1f} MiB`): "
            f"`{l_entry['filename']}` (SHA256: `{l_entry['sha256']}`)"
        )
    manifest_url = _release_asset_url(repo, tag, "prebuilt-manifest.json")
    notes += [
        "",
        "### Auto-Discovery (Default in `boot_g4.py`)",
        "",
        "```dotenv",
        "BASALT_PREBUILT=auto",
        f"BASALT_PREBUILT_MANIFEST_URL={manifest_url}",
        "```",
        "",
        "### Optional Manual Pinning (`.env`)",
        "",
        "```dotenv",
    ]
    if "basalt" in components:
        notes.append(f"BASALT_PREBUILT_URL={components['basalt']['url']}")
        notes.append(f"BASALT_PREBUILT_SHA256={components['basalt']['sha256']}")
    if "llama" in components:
        notes.append(f"LLAMA_PREBUILT_URL={components['llama']['url']}")
        notes.append(f"LLAMA_PREBUILT_SHA256={components['llama']['sha256']}")
    notes.append("```")
    notes.append("")
    (out_dir / "release-notes.md").write_text("\n".join(notes), encoding="utf-8")
    return manifest


def _run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="package_prebuilt_test_") as td:
        root = Path(td)
        # 1. Build a fake Basalt tree with junk dirs (.venv, __pycache__, tests) that must be excluded.
        b_src = root / "basalt_src"
        (b_src / "bin").mkdir(parents=True)
        (b_src / "bin" / "basalt").write_text("#!/bin/sh\necho v0.11.0\n", encoding="utf-8")
        (b_src / "bin" / "basalt-vision").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (b_src / "bin" / "unrelated-test").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (b_src / "serve" / "__pycache__").mkdir(parents=True)
        (b_src / "serve" / "server.py").write_text("# server\n", encoding="utf-8")
        (b_src / "serve" / "doctor.py").write_text("# doctor\n", encoding="utf-8")
        (b_src / "serve" / "__pycache__" / "server.cpython-312.pyc").write_bytes(b"\x00\x01")
        (b_src / "tools" / "tests").mkdir(parents=True)
        (b_src / "tools" / "model_file.py").write_text("# mf\n", encoding="utf-8")
        (b_src / "tools" / "tokenizer.py").write_text("# tok\n", encoding="utf-8")
        (b_src / "tools" / "tests" / "test_x.py").write_text("# skip\n", encoding="utf-8")
        (b_src / "data").mkdir(parents=True)
        (b_src / "data" / "flags.toml").write_text("k = 1\n", encoding="utf-8")
        (b_src / ".venv" / "bin").mkdir(parents=True)
        (b_src / ".venv" / "bin" / "python").write_text("skip", encoding="utf-8")
        (b_src / "pyproject.toml").write_text('name = "basalt"\nversion = "0.11.0"\n', encoding="utf-8")
        (b_src / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        (b_src / "CMakeLists.txt").write_text("project(basalt VERSION 0.11.0 LANGUAGES C CXX CUDA)\n", encoding="utf-8")

        dist = root / "dist"
        # Missing `.basalt_models` must conservatively report "qwen4exp" (never fabricate museglimmer).
        b_legacy_meta = pack_basalt(b_src, dist, commit="prebuilt-prebuilt-abc1234567")
        assert b_legacy_meta["commit"] == "abc1234567", b_legacy_meta["commit"]
        assert b_legacy_meta["models"] == "qwen4exp", b_legacy_meta["models"]

        # Marker-driven commit stripping + explicit `.basalt_models` preservation.
        (b_src / ".basalt_commit").write_text("prebuilt-0a7208ec7f\n", encoding="utf-8")
        (b_src / ".basalt_models").write_text("qwen4exp,museglimmer\n", encoding="utf-8")
        assert _detect_basalt_commit(b_src) == "0a7208ec7f"
        assert _detect_basalt_models(b_src) == "qwen4exp,museglimmer"

        b_meta = pack_basalt(b_src, dist, commit="abc1234567", meta_out=dist / "basalt.json")
        assert b_meta["version"] == "0.11.0"
        assert b_meta["commit"] == "abc1234567"
        assert b_meta["models"] == "qwen4exp,museglimmer"
        assert b_meta["binaries"] == ["basalt", "basalt-vision"]
        with tarfile.open(b_meta["path"], "r:gz") as tf:
            names = set(tf.getnames())
        assert "bin/basalt" in names and "bin/basalt-vision" in names
        assert "bin/unrelated-test" not in names
        assert "serve/server.py" in names and "tools/model_file.py" in names and "uv.lock" in names
        assert ".basalt_commit" in names and ".basalt_models" in names
        assert not any("__pycache__" in n or ".venv" in n or "tools/tests" in n for n in names)

        # 2. Build a fake llama.cpp bin dir with symlinks and extraneous tools that must be excluded.
        l_bin = root / "llama_build" / "bin"
        l_bin.mkdir(parents=True)
        (l_bin / "llama-server").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (l_bin / "llama-cli").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (l_bin / "libggml-cuda.so.1.3.0").write_bytes(b"ELF-fake")
        os.symlink("libggml-cuda.so.1.3.0", l_bin / "libggml-cuda.so.1")
        os.symlink("libggml-cuda.so.1", l_bin / "libggml-cuda.so")
        l_meta = pack_llama(l_bin, dist, commit="def9876543", meta_out=dist / "llama.json")
        with tarfile.open(l_meta["path"], "r:gz") as tf:
            l_names = set(tf.getnames())
            sym = tf.getmember("bin/libggml-cuda.so")
            assert sym.issym() and sym.linkname == "libggml-cuda.so.1.3.0"
        assert "bin/llama-server" in l_names and "bin/libggml-cuda.so.1.3.0" in l_names
        assert "bin/llama-cli" not in l_names
        assert ".llama_commit" in l_names

        # 3. Manifest generation & merge preservation.
        m1 = build_manifest("domoxiaojun/krupa-bot", "prebuilt-sm120", dist, basalt_meta=b_meta, llama_meta=l_meta)
        assert m1["schema_version"] == 1 and m1["arch"] == "sm_120"
        assert m1["basalt"]["sha256"] == b_meta["sha256"]
        assert m1["llama"]["sha256"] == l_meta["sha256"]
        sums = (dist / "SHA256SUMS.txt").read_text(encoding="utf-8")
        assert b_meta["filename"] in sums and l_meta["filename"] in sums

        # Rebuild basalt only while merging existing manifest -> llama preserved.
        b_meta2 = pack_basalt(b_src, dist, commit="feedface01")
        m2 = build_manifest("domoxiaojun/krupa-bot", "prebuilt-sm120", dist, basalt_meta=b_meta2, existing_manifest=m1)
        assert m2["basalt"]["commit"] == "feedface01"
        assert m2["llama"]["commit"] == "def9876543"
        assert m2["llama"]["sha256"] == l_meta["sha256"]
    print("[package_prebuilt] self-test OK")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Package & generate manifests for prebuilt Colab G4 sm_120 binaries.")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test and exit")
    sub = parser.add_subparsers(dest="cmd")

    p_b = sub.add_parser("pack-basalt", help="Pack Basalt binaries & Python serve package into tar.gz")
    p_b.add_argument("--src-or-pkg", required=True, type=Path)
    p_b.add_argument("--out", required=True, type=Path)
    p_b.add_argument("--commit", default="")
    p_b.add_argument("--version", default="")
    p_b.add_argument("--cuda-version", default="13.0")
    p_b.add_argument("--min-driver", type=int, default=580)
    p_b.add_argument("--models", default="auto")
    p_b.add_argument("--arch", default="sm_120")
    p_b.add_argument("--meta-out", type=Path, default=None)

    p_l = sub.add_parser("pack-llama", help="Pack llama-server & lib*.so* into tar.gz")
    p_l.add_argument("--bin-dir", required=True, type=Path)
    p_l.add_argument("--out", required=True, type=Path)
    p_l.add_argument("--commit", default="")
    p_l.add_argument("--cuda-version", default="13.0")
    p_l.add_argument("--min-driver", type=int, default=580)
    p_l.add_argument("--arch", default="sm_120")
    p_l.add_argument("--meta-out", type=Path, default=None)

    p_m = sub.add_parser("manifest", help="Generate prebuilt-manifest.json, SHA256SUMS.txt, and release-notes.md")
    p_m.add_argument("--repo", required=True)
    p_m.add_argument("--tag", default="prebuilt-sm120")
    p_m.add_argument("--out", required=True, type=Path)
    p_m.add_argument("--basalt-meta", type=Path, default=None)
    p_m.add_argument("--llama-meta", type=Path, default=None)
    p_m.add_argument("--merge-existing", type=Path, default=None)
    p_m.add_argument("--cuda-version", default="13.0")
    p_m.add_argument("--min-driver", type=int, default=580)
    p_m.add_argument("--glibc-version", default="2.39")

    args = parser.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    if args.cmd == "pack-basalt":
        meta = pack_basalt(
            args.src_or_pkg,
            args.out,
            commit=args.commit,
            version=args.version,
            cuda_version=args.cuda_version,
            min_driver=args.min_driver,
            models=args.models,
            arch=args.arch,
            meta_out=args.meta_out,
        )
        print(json.dumps(meta, ensure_ascii=False))
        return 0
    if args.cmd == "pack-llama":
        meta = pack_llama(
            args.bin_dir,
            args.out,
            commit=args.commit,
            cuda_version=args.cuda_version,
            min_driver=args.min_driver,
            arch=args.arch,
            meta_out=args.meta_out,
        )
        print(json.dumps(meta, ensure_ascii=False))
        return 0
    if args.cmd == "manifest":
        b_meta = json.loads(args.basalt_meta.read_text(encoding="utf-8")) if args.basalt_meta and args.basalt_meta.is_file() else None
        l_meta = json.loads(args.llama_meta.read_text(encoding="utf-8")) if args.llama_meta and args.llama_meta.is_file() else None
        existing = None
        if args.merge_existing and args.merge_existing.is_file():
            try:
                existing = json.loads(args.merge_existing.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                print(f"[package_prebuilt] WARNING: ignoring unreadable existing manifest {args.merge_existing}: {exc}", file=sys.stderr)
        m = build_manifest(
            args.repo,
            args.tag,
            args.out,
            basalt_meta=b_meta,
            llama_meta=l_meta,
            existing_manifest=existing,
            cuda_version=args.cuda_version,
            min_driver=args.min_driver,
            glibc_version=args.glibc_version,
        )
        print(json.dumps(m, ensure_ascii=False))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
