#!/usr/bin/env python3
"""Async aiohttp integration tests for rag_gateway.py media & self-heal paths (EVAL-04).

Covers high-risk runtime regressions previously unexercised by pure-function self-tests:
  1. LTX-2.5 video generation (async & sync) succeeds without UnboundLocalError and records fp8 precision.
  2. Synchronous video mode mounts the WS progress watcher so progress updates prevent false 300s stall kills.
  3. True video stall + non-draining queue triggers comfy_soft_restart, with 120s cooldown preventing restart storms.
  4. _comfy_idle_reaper_loop survives transient exceptions and continues reaping VRAM on subsequent ticks.
  5. /health exposes last_business_activity_ts & idle_sec after real /v1/* traffic.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "skill" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rag_gateway as gw  # noqa: E402


async def _start_app(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


class RagGatewayAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.api_key = "async-eval-test-key"
        self.key_file = self.work / ".api_key"
        self.key_file.write_text(self.api_key + "\n", encoding="utf-8")
        self._runners: list[web.AppRunner] = []
        self._old_env = {
            k: os.environ.get(k)
            for k in (
                "COMFYUI_VIDEO_STALL_TIMEOUT_SEC",
                "COMFYUI_AUTO_RESTART",
                "COMFYUI_VIDEO_LOG_FILE",
                "COMFYUI_IDLE_UNLOAD_SEC",
            )
        }
        os.environ["COMFYUI_VIDEO_LOG_FILE"] = str(self.work / "video_jobs.log")
        os.environ["COMFYUI_VIDEO_STALL_TIMEOUT_SEC"] = "0.4"
        os.environ["COMFYUI_AUTO_RESTART"] = "1"
        os.environ["COMFYUI_IDLE_UNLOAD_SEC"] = "1"

        self.comfy_state: dict[str, Any] = {
            "mode": "fast_complete",  # fast_complete | ws_keepalive_sync | stall_zombie
            "prompts": [],
            "history": {},
            "queue_running": [],
            "free_calls": [],
            "interrupt_calls": 0,
            "ws_clients": [],
            "stats_fail_once": False,
            "stats_calls": 0,
            "torch_reserved_bytes": 4 * 1024**3,
        }

        self.basalt_url = await self._start_mock_basalt()
        self.comfy_url = await self._start_mock_comfy()

    async def asyncTearDown(self) -> None:
        for runner in reversed(self._runners):
            await runner.cleanup()
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    async def _start_mock_basalt(self) -> str:
        app = web.Application()

        async def health(_req: web.Request) -> web.Response:
            return web.json_response({"status": "ok", "loaded": True})

        async def models(_req: web.Request) -> web.Response:
            return web.json_response({"object": "list", "data": [{"id": "qwen4", "object": "model"}]})

        app.router.add_get("/health", health)
        app.router.add_get("/v1/models", models)
        runner, url = await _start_app(app)
        self._runners.append(runner)
        return url

    async def _start_mock_comfy(self) -> str:
        st = self.comfy_state
        app = web.Application()

        async def ws_handler(req: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            st["ws_clients"].append(ws)
            try:
                async for _ in ws:
                    pass
            finally:
                if ws in st["ws_clients"]:
                    st["ws_clients"].remove(ws)
            return ws

        async def post_prompt(req: web.Request) -> web.Response:
            body = await req.json()
            pid = f"p-{len(st['prompts']) + 1}"
            st["prompts"].append({"id": pid, "body": body})
            mode = st["mode"]
            if mode == "fast_complete":
                st["history"][pid] = {
                    "status": {"completed": True, "status_str": "success"},
                    "outputs": {
                        "99": {
                            "videos": [{"filename": "ltx_out.mp4", "subfolder": "video", "type": "output"}]
                        }
                    },
                }

                async def _notify_done() -> None:
                    await asyncio.sleep(0.03)
                    for ws in list(st["ws_clients"]):
                        if not ws.closed:
                            await ws.send_json({"type": "execution_success", "data": {"prompt_id": pid}})

                asyncio.create_task(_notify_done())
            elif mode == "ws_keepalive_sync":
                st["queue_running"] = [[0, pid, {}, {}, []]]

                async def _stream_progress_then_finish() -> None:
                    # Emit 6 WS progress ticks over ~0.66s (> 0.4s stall timeout) to prove sync mode stays alive.
                    for step in range(1, 7):
                        await asyncio.sleep(0.11)
                        for ws in list(st["ws_clients"]):
                            if not ws.closed:
                                await ws.send_json(
                                    {
                                        "type": "progress",
                                        "data": {"prompt_id": pid, "value": step, "max": 6, "node": "KSampler"},
                                    }
                                )
                    st["queue_running"] = []
                    st["history"][pid] = {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {
                            "99": {
                                "videos": [{"filename": "sync_kept_alive.mp4", "subfolder": "video", "type": "output"}]
                            }
                        },
                    }
                    for ws in list(st["ws_clients"]):
                        if not ws.closed:
                            await ws.send_json({"type": "execution_success", "data": {"prompt_id": pid}})

                asyncio.create_task(_stream_progress_then_finish())
            elif mode == "stall_zombie":
                # Prompt stays stuck in running queue even after /interrupt, simulating a CUDA zombie.
                st["queue_running"] = [[0, pid, {}, {}, []]]
            return web.json_response({"prompt_id": pid})

        async def get_history(req: web.Request) -> web.Response:
            pid = req.match_info["pid"]
            rec = st["history"].get(pid)
            return web.json_response({pid: rec} if rec else {})

        async def get_queue(_req: web.Request) -> web.Response:
            return web.json_response({"queue_running": list(st["queue_running"]), "queue_pending": []})

        async def post_free(req: web.Request) -> web.Response:
            body = await req.json()
            st["free_calls"].append(body)
            if body.get("unload_models"):
                st["torch_reserved_bytes"] = 64 * 1024**2
            return web.json_response({"ok": True})

        async def post_interrupt(_req: web.Request) -> web.Response:
            st["interrupt_calls"] += 1
            return web.json_response({"ok": True})

        async def get_view(_req: web.Request) -> web.Response:
            return web.Response(body=b"\x00\x00\x00\x18ftypmp42mock-video", content_type="video/mp4")

        async def get_system_stats(_req: web.Request) -> web.Response:
            st["stats_calls"] += 1
            if st["stats_fail_once"]:
                st["stats_fail_once"] = False
                raise RuntimeError("injected transient system_stats failure")
            return web.json_response(
                {
                    "system": {"os": "posix"},
                    "devices": [
                        {
                            "name": "RTX PRO 6000",
                            "vram_total": 96 * 1024**3,
                            "vram_free": 90 * 1024**3,
                            "torch_vram_total": st["torch_reserved_bytes"],
                            "torch_vram_free": 0,
                        }
                    ],
                }
            )

        app.router.add_get("/ws", ws_handler)
        app.router.add_post("/prompt", post_prompt)
        app.router.add_get("/history/{pid}", get_history)
        app.router.add_get("/queue", get_queue)
        app.router.add_post("/free", post_free)
        app.router.add_post("/interrupt", post_interrupt)
        app.router.add_get("/view", get_view)
        app.router.add_get("/system_stats", get_system_stats)
        runner, url = await _start_app(app)
        self._runners.append(runner)
        return url

    async def _start_gateway(self, packs: str = "all") -> tuple[web.Application, str]:
        args = argparse.Namespace(
            host="127.0.0.1",
            port=0,
            basalt_url=self.basalt_url,
            embed_url=self.basalt_url,
            rerank_url=self.basalt_url,
            embed_alias="qwen3-embed",
            rerank_alias="qwen3-rerank",
            disable_rag=True,
            comfy_url=self.comfy_url,
            comfy_packs=packs,
            comfy_key_file="",
            instance_meta_file="",
            api_key_file=str(self.key_file),
            allowed_hosts="127.0.0.1,localhost",
        )
        app = gw.build_web_app(args)
        runner, url = await _start_app(app)
        self._runners.append(runner)
        return app, url

    async def test_ltx25_video_generation_no_unbound_local_and_health_activity(self) -> None:
        _, gw_url = await self._start_gateway("all")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with aiohttp.ClientSession() as sess:
            async with sess.post(
                f"{gw_url}/v1/videos/generations",
                headers=headers,
                json={
                    "model": "ltx-2.5-uncensored",
                    "prompt": "a golden retriever running on a sunlit beach",
                    "async": False,
                    "response_format": "url",
                },
            ) as resp:
                body = await resp.json()
                self.assertEqual(resp.status, 200, body)
                self.assertEqual(body["model"], "ltx-2.5-uncensored")
                self.assertIn("/view?", body["data"][0]["url"])

            # Verify /health exposes business activity tracking.
            async with sess.get(f"{gw_url}/health") as hresp:
                hdata = await hresp.json()
                self.assertEqual(hresp.status, 200)
                self.assertGreater(hdata.get("last_business_activity_ts", 0), 0)
                self.assertIsNotNone(hdata.get("idle_sec"))

        # Confirm video_jobs.log recorded fp8 precision instead of legacy int8.
        vlog = (self.work / "video_jobs.log").read_text(encoding="utf-8")
        self.assertIn("precision=fp8", vlog)
        self.assertNotIn("precision=int8", vlog)

    async def test_sync_video_mounts_ws_watcher_and_survives_past_stall_timeout(self) -> None:
        self.comfy_state["mode"] = "ws_keepalive_sync"
        _, gw_url = await self._start_gateway("all")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with aiohttp.ClientSession() as sess:
            async with sess.post(
                f"{gw_url}/v1/videos/generations",
                headers=headers,
                json={
                    "model": "ltx-2.5-uncensored",
                    "prompt": "ocean waves at dusk",
                    "async": False,
                    "response_format": "url",
                },
            ) as resp:
                body = await resp.json()
                self.assertEqual(resp.status, 200, body)
                self.assertIn("sync_kept_alive.mp4", body["data"][0]["url"])
        self.assertEqual(self.comfy_state["interrupt_calls"], 0)

    async def test_video_stall_triggers_isolated_soft_restart_with_cooldown(self) -> None:
        self.comfy_state["mode"] = "stall_zombie"
        os.environ["COMFYUI_VIDEO_STALL_TIMEOUT_SEC"] = "0.2"
        app, gw_url = await self._start_gateway("all")

        # Intercept tmux/subprocess and speed up the 30s drain loop so the test exercises
        # the full stall -> interrupt -> still-draining -> comfy_soft_restart -> cooldown path in ~2s.
        restart_calls: list[str] = []
        orig_run = subprocess.run
        orig_path_is_file = Path.is_file
        orig_monotonic = gw.time.monotonic
        orig_sleep = asyncio.sleep
        time_offset = [0.0]

        def _fake_run(cmd: list[str], *a: Any, **kw: Any) -> Any:
            if isinstance(cmd, list) and cmd and cmd[0] in ("tmux", "pkill", "pgrep"):
                if cmd[:2] == ["tmux", "kill-session"]:
                    restart_calls.append("kill-session")
                elif cmd[:2] == ["tmux", "new-session"]:
                    restart_calls.append("new-session")
                return type("R", (), {"returncode": 0 if cmd[0] == "tmux" else 1, "stdout": "", "stderr": ""})()
            return orig_run(cmd, *a, **kw)

        def _fake_is_file(path_obj: Path) -> bool:
            if str(path_obj).endswith("run_comfyui.sh"):
                return True
            return orig_path_is_file(path_obj)

        def _fast_monotonic() -> float:
            return orig_monotonic() + time_offset[0]

        async def _fast_sleep(delay: float, *a: Any, **kw: Any) -> None:
            if delay >= 0.45:
                time_offset[0] += delay
                await orig_sleep(0.01)
                return
            await orig_sleep(min(delay, 0.02))

        subprocess.run = _fake_run  # type: ignore[assignment]
        Path.is_file = _fake_is_file  # type: ignore[assignment]
        gw.time.monotonic = _fast_monotonic  # type: ignore[assignment]
        gw.asyncio.sleep = _fast_sleep  # type: ignore[assignment]
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            async with aiohttp.ClientSession() as sess:
                # Submit two stalled videos back-to-back; first triggers restart, second hits 120s cooldown.
                for idx in range(2):
                    async with sess.post(
                        f"{gw_url}/v1/videos/generations",
                        headers=headers,
                        json={
                            "model": "ltx-2.5-uncensored",
                            "prompt": f"stalled test video #{idx}",
                            "async": False,
                            "force": True,
                        },
                    ) as resp:
                        self.assertEqual(resp.status, 504)
                        txt = await resp.text()
                        self.assertIn("no progress", txt)
        finally:
            subprocess.run = orig_run  # type: ignore[assignment]
            Path.is_file = orig_path_is_file  # type: ignore[assignment]
            gw.time.monotonic = orig_monotonic  # type: ignore[assignment]
            gw.asyncio.sleep = orig_sleep  # type: ignore[assignment]

        self.assertGreaterEqual(self.comfy_state["interrupt_calls"], 2)
        self.assertEqual(restart_calls.count("kill-session"), 1, f"expected cooldown to limit restart to 1, got {restart_calls}")
        self.assertEqual(restart_calls.count("new-session"), 1, f"expected 1 restart launch, got {restart_calls}")

    async def test_idle_reaper_loop_survives_exception_and_reaps_vram(self) -> None:
        # Force reaper exception on first check, then verify loop stays alive and triggers /free on later tick.
        orig_sleep = asyncio.sleep
        os.environ["COMFYUI_IDLE_UNLOAD_SEC"] = "1"
        self.comfy_state["stats_fail_once"] = True
        self.comfy_state["torch_reserved_bytes"] = 6 * 1024**3

        async def _fast_sleep(delay: float, *a: Any, **kw: Any) -> None:
            await orig_sleep(min(delay, 0.05), *a, **kw)

        gw.asyncio.sleep = _fast_sleep  # type: ignore[assignment]
        try:
            app, _ = await self._start_gateway("all")
            # Wait briefly so reaper runs multiple iterations: iteration 1 raises, subsequent ticks succeed & reap.
            deadline = asyncio.get_running_loop().time() + 2.5
            while asyncio.get_running_loop().time() < deadline:
                if any(c.get("unload_models") for c in self.comfy_state["free_calls"]):
                    break
                await orig_sleep(0.05)
            reaper_task = app.get("comfy_reaper_task")
            if reaper_task is not None:
                self.assertFalse(reaper_task.done(), "reaper loop exited permanently after transient exception")
        finally:
            gw.asyncio.sleep = orig_sleep  # type: ignore[assignment]

        self.assertGreaterEqual(self.comfy_state["stats_calls"], 2)
        self.assertTrue(
            any(c.get("unload_models") for c in self.comfy_state["free_calls"]),
            f"expected idle reaper to invoke /free unload_models=True, got {self.comfy_state['free_calls']}",
        )


if __name__ == "__main__":
    unittest.main()
