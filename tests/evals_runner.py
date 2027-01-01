#!/usr/bin/env python3
"""Unified offline Evals runner (EVAL-01 .. EVAL-08) built from 72 historical git commits.

Usage:
    uv run --no-project --with aiohttp python -B tests/evals_runner.py
"""
from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class EvalSpec:
    eval_id: str
    title: str
    cmd: list[str]
    env_extra: dict[str, str] | None = None


EVALS: list[EvalSpec] = [
    EvalSpec(
        "EVAL-01",
        "Telegram 429 分层降级与抗风暴",
        [
            "go",
            "test",
            "-race",
            "-count=1",
            "-run",
            "TestClientRetry429|TestClientNo429Retry|TestStreamUpdater",
            "./internal/tgapi",
            "./internal/bot",
        ],
    ),
    EvalSpec(
        "EVAL-02",
        "G4 异步分配、重启恢复、实例归属、503/429 与取消",
        [
            "bash",
            "-c",
            "set -euo pipefail; uv run --no-project python -B -m unittest tests/colab_adopt_test.py tests/colab_allocator_test.py && bash tests/start_g4_retry.sh",
        ],
    ),
    EvalSpec(
        "EVAL-03",
        "Telegram HTML 白名单闭合防 400",
        [
            "go",
            "test",
            "-race",
            "-count=1",
            "-run",
            "TestAllCardsValidTelegramHTML|TestLiveCardEscapesRedactedStageHTML",
            "./internal/bot",
        ],
    ),
    EvalSpec(
        "EVAL-04",
        "Basalt/ComfyUI 异步视频、Watchdog 与僵尸自愈",
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "aiohttp",
            "python",
            "-B",
            "-m",
            "unittest",
            "tests/rag_gateway_async_test.py",
        ],
    ),
    EvalSpec(
        "EVAL-05",
        "跨 Go/Python 5 端 Pack/VRAM 契约一致性",
        [
            "uv",
            "run",
            "--no-project",
            "python",
            "-B",
            "-m",
            "unittest",
            "tests/cross_lang_contract_test.py",
        ],
    ),
    EvalSpec(
        "EVAL-06",
        "Colab 异构环境引导、预编译校验与进程组回收",
        [
            "bash",
            "-c",
            (
                "set -euo pipefail; "
                "BASALT_KEY=ci-dummy PUBLIC_HOST=ci.example.invalid TUNNEL_MODE=cf "
                "uv run --no-project python -B skill/scripts/boot_g4.py --dry-run >/dev/null && "
                "uv run --no-project python -B skill/scripts/package_prebuilt.py --self-test >/dev/null && "
                "uv run --no-project python -B skill/scripts/audio_server.py --self-test >/dev/null"
            ),
        ],
    ),
    EvalSpec(
        "EVAL-07",
        "Shell 夹具 PATH 隔离防 uv 自递归",
        ["bash", "tests/instances.sh"],
        env_extra={"UV_PYTHON_PREFERENCE": "only-system"},
    ),
    EvalSpec(
        "EVAL-08",
        "多实例 Gateway 路由、计费与密钥并发边界",
        [
            "go",
            "test",
            "-race",
            "-count=1",
            "./internal/gateway",
            "./cmd/g4bot",
        ],
    ),
]


def main() -> int:
    print(f"{'EVAL':<9} {'SCORE':<7} {'TIME':<8} {'STATUS':<6} TITLE")
    print("-" * 78)
    passed = 0
    total_start = time.monotonic()
    for spec in EVALS:
        env = os.environ.copy()
        if spec.env_extra:
            env.update(spec.env_extra)
        t0 = time.monotonic()
        proc = subprocess.run(
            spec.cmd,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        dt = time.monotonic() - t0
        ok = proc.returncode == 0
        if ok:
            passed += 1
        score = "100/100" if ok else "0/100"
        status = "PASS" if ok else "FAIL"
        print(f"{spec.eval_id:<9} {score:<7} {dt:6.2f}s  {status:<6} {spec.title}")
        if not ok:
            tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-25:]
            for line in tail:
                print(f"    | {line}")
    total_dt = time.monotonic() - total_start
    print("-" * 78)
    print(f"Summary: {passed}/{len(EVALS)} Evals PASSED in {total_dt:.2f}s")
    return 0 if passed == len(EVALS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
