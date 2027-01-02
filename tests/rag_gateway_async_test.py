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
import base64
import json
import os
import shutil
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
                "COMFYUI_JOB_STATE",
                "COMFYUI_REUSE_H3",
                "COMFYUI_IDLE_UNLOAD_SEC",
            )
        }
        os.environ["COMFYUI_VIDEO_LOG_FILE"] = str(self.work / "video_jobs.log")
        os.environ.pop("COMFYUI_JOB_STATE", None)
        os.environ["COMFYUI_REUSE_H3"] = "1"
        os.environ["COMFYUI_VIDEO_STALL_TIMEOUT_SEC"] = "0.4"
        os.environ["COMFYUI_AUTO_RESTART"] = "1"
        os.environ["COMFYUI_IDLE_UNLOAD_SEC"] = "1"

        self.comfy_state: dict[str, Any] = {
            "mode": "fast_complete",  # fast_complete | ws_keepalive_sync | stall_zombie | ws_drop_complete | cancel_sync
            "prompts": [],
            "history": {},
            "queue_running": [],
            "free_calls": [],
            "interrupt_calls": 0,
            "ws_clients": [],
            "ws_connect_attempts": 0,
            "ws_reject": False,
            "view_queries": [],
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
        app = web.Application(client_max_size=8 << 20)
        self.chat_bodies = []
        self.chat_preset = gw.catalog.CHAT[0]
        self.basalt_chat_handler: Any = None

        async def health(_req: web.Request) -> web.Response:
            return web.json_response({"status": "ok", "loaded": True})

        async def models(_req: web.Request) -> web.Response:
            return web.json_response({"object": "list", "data": [{"id": self.chat_preset["Alias"], "object": "model"}]})

        async def props(_req: web.Request) -> web.Response:
            return web.json_response({"model_alias": self.chat_preset["Alias"], "model_path": self.chat_preset["FileName"]})

        async def chat(req: web.Request) -> web.Response:
            if req.headers.get("Authorization") != f"Bearer {self.api_key}":
                return web.json_response({"error": "unauthorized"}, status=401)
            raw = await req.read()
            self.chat_bodies.append(raw)
            if callable(self.basalt_chat_handler):
                return await self.basalt_chat_handler(req, raw)
            return web.json_response({"id": "chat-ok", "choices": []})

        app.router.add_get("/health", health)
        app.router.add_get("/v1/models", models)
        app.router.add_get("/props", props)
        for path in gw._CHAT_PATHS:
            app.router.add_post(path, chat)
        runner, url = await _start_app(app)
        self._runners.append(runner)
        return url

    async def _start_mock_comfy(self) -> str:
        st = self.comfy_state
        app = web.Application()

        async def ws_handler(req: web.Request) -> web.StreamResponse:
            st["ws_connect_attempts"] += 1
            if st["ws_reject"]:
                return web.Response(status=503, text="ws temporarily down")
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
            elif mode == "ws_drop_complete":
                # Keep prompt running past stall_timeout while WS is unavailable, then finish cleanly.
                st["queue_running"] = [[0, pid, {}, {}, []]]

                async def _finish_without_ws() -> None:
                    await asyncio.sleep(0.65)
                    st["queue_running"] = []
                    st["history"][pid] = {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {
                            "99": {
                                "videos": [{"filename": "ws_lost_healthy.mp4", "subfolder": "video", "type": "output"}]
                            }
                        },
                    }

                asyncio.create_task(_finish_without_ws())
            elif mode == "cancel_sync":
                st["queue_running"] = [[0, pid, {}, {}, []]]
            elif mode == "image_fast":
                st["history"][pid] = {
                    "status": {"completed": True, "status_str": "success"},
                    "outputs": {
                        "29": {
                            "images": [{"filename": "edited.png", "subfolder": "", "type": "output"}]
                        }
                    },
                }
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
            if st.get("reject_free"):
                return web.Response(status=503)
            if body.get("unload_models"):
                st["torch_reserved_bytes"] = 64 * 1024**2
                st["free_gib"] = 95
            return web.json_response({"ok": True})

        async def post_interrupt(_req: web.Request) -> web.Response:
            st["interrupt_calls"] += 1
            if st["mode"] == "cancel_sync":
                st["queue_running"] = []
            return web.json_response({"ok": True})

        async def get_view(req: web.Request) -> web.Response:
            st["view_queries"].append(req.query_string)
            return web.Response(body=b"\x00\x00\x00\x18ftypmp42mock-video", content_type="video/mp4")

        async def post_upload_image(_req: web.Request) -> web.Response:
            return web.json_response({"name": "uploaded_ref.png", "subfolder": "", "type": "input"})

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
                            "vram_free": st.get("free_gib", 90) * 1024**3,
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
        app.router.add_post("/upload/image", post_upload_image)
        app.router.add_get("/view", get_view)
        app.router.add_get("/system_stats", get_system_stats)
        runner, url = await _start_app(app)
        self._runners.append(runner)
        return url

    async def _start_gateway(self, packs: str = "all", comfy_key_file: str = "") -> tuple[web.Application, str]:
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
            comfy_key_file=comfy_key_file,
            instance_meta_file=str(self.work / "identity.json"),
            api_key_file=str(self.key_file),
            allowed_hosts="127.0.0.1,localhost",
        )
        app = gw.build_web_app(args)
        runner, url = await _start_app(app)
        self._runners.append(runner)
        return app, url

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "media tools missing")
    async def test_h3_mixed_references(self) -> None:
        _, root = await self._start_gateway("h3_ref")
        def fixture(name, source):
            path = self.work / name
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-t", "2", str(path)],
                           check=True, timeout=10)
            return base64.b64encode(path.read_bytes()).decode()
        video = await asyncio.to_thread(fixture, "clip.mp4", "color=c=blue:s=64x64:r=24")
        audio = await asyncio.to_thread(fixture, "clip.wav", "sine=frequency=220")
        async with aiohttp.ClientSession(headers={"Authorization": f"Bearer {self.api_key}"}) as sess:
            payload = dict(prompt="mountains", reference_videos_b64=[video], reference_audios_b64=[audio], response_format="url")
            async with sess.post(root+"/v1/videos/generations", json=payload) as resp:
                self.assertEqual(resp.status, 200, await resp.text())
            graph = self.comfy_state['prompts'][-1]['body']['prompt']
            inputs = graph['5']['inputs']
            self.assertEqual(graph[inputs['ref_audios.ref_audio_0'][0]]['class_type'], 'LoadAudio')
            self.assertEqual(graph[inputs['ref_videos.ref_video_0'][0]]['class_type'], 'GetVideoComponents')
            payload['reference_videos_b64'] = [audio]
            async with sess.post(root+"/v1/videos/generations", json=payload) as resp:
                self.assertEqual(resp.status, 400, await resp.text())

    async def test_media_journal_and_image_queue(self) -> None:
        journal = self.work / "jobs.json"
        os.environ["COMFYUI_JOB_STATE"] = str(journal)
        app, root = await self._start_gateway("h3_image,h3_ref")
        headers = {"Authorization": "Bearer " + self.api_key, "X-G4-Media-Instance": "Beta-1"}
        async with aiohttp.ClientSession(headers=headers) as s:
            async def post(path, body, status):
                async with s.post(root + path, json=body) as resp:
                    self.assertEqual(resp.status, status, await resp.text())
                    return await resp.json()

            base = "/v1/images/generations"
            payload = {"async": True, "prompt": "private test prompt"}
            self.comfy_state["mode"] = "image_fast"
            async with app["comfy_sem"]:
                first = await post(base, payload, 202)
                self.assertTrue(first["id"].endswith(".Beta-1"))
                self.assertEqual(first["poll_url"], base + "/" + first["id"])
                self.assertEqual((await post(base, payload, 409))["id"], first["id"])
                other = await post(base, dict(payload, force=True), 202)
                async with s.delete(root + other["poll_url"]) as resp:
                    self.assertEqual(resp.status, 200)
            await asyncio.wait_for(asyncio.shield(app["video_jobs"][first["id"]]["task"]), 5)
            self.assertEqual(app["video_jobs"][other["id"]]["status"], "cancelled")
            self.assertNotIn(payload["prompt"], journal.read_text())
            self.assertEqual(len(self.comfy_state["prompts"]), 1)
            async with s.get(root + "/v1/videos/generations/" + first["id"]) as resp:
                self.assertEqual(resp.status, 404)
            async with s.get(root + base) as resp:
                self.assertEqual(len((await resp.json())["data"]), 2)
            await self._runners.pop().cleanup()
            # Crash after ComfyUI accepted work: reattach by prompt_id without another POST.
            records = json.loads(journal.read_text())
            records[0].update(status="running", phase="generating_image", outputs=[])
            journal.write_text(json.dumps(records))
            app, root = await self._start_gateway("h3_image,h3_ref")
            for _ in range(60):
                async with s.get(root + first["poll_url"]) as resp:
                    result = await resp.json()
                if result.get("status") == "completed":
                    break
                await asyncio.sleep(0.05)
            self.assertEqual(result["status"], "completed", result)
            self.assertTrue(result["data"][0]["b64_json"])
            content_url = result["data"][0]["url"]
            self.assertTrue(content_url.startswith(first["poll_url"] + "?response_format=content"))
            async with s.get(root + content_url) as resp:
                self.assertEqual(await resp.read(), base64.b64decode(result["data"][0]["b64_json"]))
            async with s.get(root + content_url.replace("index=0", "index=1")) as resp:
                self.assertEqual(resp.status, 400)
            self.assertEqual(len(self.comfy_state["prompts"]), 1)

    async def test_h3_warm_switch_and_free_confirmation(self) -> None:
        app, root = await self._start_gateway("h3_image,h3_ref")
        st = self.comfy_state
        async with aiohttp.ClientSession(headers={"Authorization": "Bearer " + self.api_key}) as s:
            st["mode"] = "image_fast"
            img = {"prompt": "bridge", "response_format": "url"}
            async with s.post(root + "/v1/images/generations", json=img) as resp:
                self.assertEqual(resp.status, 200, await resp.text())
            st["mode"] = "fast_complete"
            async with s.post(root + "/v1/videos/generations", json=dict(img, image_b64="eA==")) as resp:
                self.assertEqual(resp.status, 200, await resp.text())
            self.assertEqual(st["free_calls"], [])
            st.update(mode="image_fast", free_gib=2, reject_free=True)
            async with s.post(root + "/v1/images/edits", json=dict(img, image_b64="eA==", **{"async": True})) as resp:
                self.assertEqual(resp.status, 202, await resp.text())
                jid = (await resp.json())["id"]
            rec = app["video_jobs"][jid]
            if rec["task"]:
                await asyncio.wait_for(asyncio.shield(rec["task"]), 5)
            self.assertEqual(rec["status"], "completed")
            self.assertTrue(st["free_calls"])
            self.assertFalse(rec["freed"])

    async def test_chat_identity_and_hot_switch(self) -> None:
        def publish(preset):
            self.chat_preset = preset
            (self.work / "identity.json").write_text(json.dumps({"basalt": {
                "alias": preset["Alias"], "weight_file": preset["FileName"], "hf_repo": preset["HFRepo"],
            }}), encoding="utf-8")

        publish(gw.catalog.CHAT[-1])
        _, url = await self._start_gateway()
        exact = gw.catalog.chat_route_id(self.chat_preset)
        async with aiohttp.ClientSession(headers={"Authorization": f"Bearer {self.api_key}"}) as sess:
            for path in gw._CHAT_PATHS:
                for name, code in (("auto", 200), (exact, 200), ("qwen4", 503), ("typo", 404), ("", 400)):
                    async with sess.post(url + path, json={"model": name}) as response:
                        self.assertEqual(response.status, code, await response.text())
                        if code == 200:
                            self.assertEqual(response.headers["X-G4-Served-Model"], "muse-glimmer")
                            self.assertEqual(json.loads(self.chat_bodies[-1])["model"], "muse-glimmer")
            async with sess.get(url + "/v1/models/" + exact) as response:
                self.assertEqual((await response.json())["id"], exact)
            path = url + "/v1/chat/completions"
            raw = b'{"messages":[{"model":"qwen4","content":"' + b'x' * (3 << 20) + b'\\\""}],"mod\\u0065l":"auto"}'
            async with sess.post(path, data=raw) as response:
                self.assertEqual(response.status, 200, await response.text())
                self.assertEqual(self.chat_bodies[-1], raw.replace(b'"auto"', b'"muse-glimmer"'))
            count = len(self.chat_bodies)
            async with sess.post(path, data=raw[:-1]+b',"model":"qwen4"}') as response:
                self.assertEqual(response.status, 400)
            publish(gw.catalog.CHAT[-2])  # same family, different weight file
            async with sess.post(path, json={"model": "auto"}, headers={"X-G4-Expected-Model": exact}) as response:
                self.assertEqual(response.status, 503)
            publish(gw.catalog.CHAT[0])
            async with sess.post(path, json={"model": "muse-glimmer"}) as response:
                self.assertEqual(response.status, 503)
            self.assertEqual(len(self.chat_bodies), count)
            async with sess.post(path, json={"model": "qwen4"}) as response:
                self.assertEqual(response.status, 200, await response.text())

    async def test_h3_routes_and_reference_graphs(self) -> None:
        _, url = await self._start_gateway("h3_image,h3_video")
        _, ref_url = await self._start_gateway("h3_ref")
        ref = base64.b64encode(b"mock image").decode()
        async with aiohttp.ClientSession(headers={"Authorization": f"Bearer {self.api_key}"}) as sess:
            async def request(root, path, code=200, **kw):
                async with sess.post(root+"/v1/"+path, json=dict(prompt="mountains", response_format="url", **kw)) as resp:
                    result = await resp.json()
                    self.assertEqual(resp.status, code, result)
                    return result

            async with sess.get(url + "/v1/models") as response:
                rows = {row['id']: row for row in (await response.json())['data']}
                self.assertTrue(rows['minimax-h3']['capabilities']['first_last_frame'])
                self.assertNotIn('minimax-h3-ref', rows)
                self.assertEqual(rows['minimax-h3-image']['weights']['text_encoder'], rows['minimax-h3']['weights']['text_encoder'])
            path = "videos/generations"
            for kwargs, mode in (({}, "t2v"), ({"image_b64": ref}, "i2v"),
                                 ({"image_b64": ref, "last_image_b64": ref}, "fl2v")):
                body = await request(url, path, **kwargs)
                self.assertEqual((body['mode'], body['frames'], body['fps']), (mode, 124, 24))
                graph = self.comfy_state['prompts'][-1]['body']['prompt']
                self.assertEqual(graph['5']['class_type'], 'MiniMaxH3ImageToVideo')
                self.assertEqual('last_frame' in graph['5']['inputs'], mode == 'fl2v')
                self.assertEqual(graph['14']['inputs']['audio'], ['13', 0])
            await request(url, path, 400, last_image_b64=ref)
            await request(url, path, 400, model="minimax-h3-ref", image_b64=ref)
            await request(url, path, 400, fps=16)
            await request(url, path, 400, duration=16)
            await request(ref_url, path, 400)
            await request(ref_url, path, 400, reference_images_b64=[ref]*10)
            result = await request(ref_url, path, reference_images_b64=[ref]*2)
            self.assertEqual(result['mode'], 'r2v')
            cond = self.comfy_state['prompts'][-1]['body']['prompt']['5']
            self.assertIn('ref_images.ref_image_1', cond['inputs'])
            self.assertEqual(cond['class_type'], 'MiniMaxH3ReferenceToVideo')
            self.comfy_state['mode'] = 'image_fast'
            result = await request(url, 'images/generations', size='4096x4096')
            self.assertEqual(result['width'], 4096)
            await request(url, 'images/edits', image_b64=ref, reference_images_b64=[ref]*15)
            graph = self.comfy_state['prompts'][-1]['body']['prompt']
            self.assertIn('images.image_16', graph['5']['inputs'])
            self.assertEqual(graph['7']['inputs']['steps'], 6)
            await request(url, 'images/edits', 400, image_b64=ref, mask_b64=ref)
            await request(url, 'images/edits', 400, image_b64=ref, reference_images_b64=[ref]*16)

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

    async def test_reaper_adopts_warm_vmm_after_gateway_restart(self):
        from unittest.mock import patch
        sample = "/opt/envs/comfyui/bin/python, 64950\n/opt/envs/other/bin/python, 71000\n"
        with patch.object(subprocess, "check_output", return_value=sample):
            self.assertEqual(gw._comfy_process_mib(), 64950)
        st = self.comfy_state
        st.update(free_gib=11, torch_reserved_bytes=32 << 20)
        sleep = asyncio.sleep

        async def fast(delay):
            await sleep(min(delay, 0.04))

        with patch.object(gw, "_comfy_process_mib", return_value=64950), patch.object(gw.asyncio, "sleep", fast):
            await self._start_gateway("h3_image,h3_ref")
            for _ in range(60):
                await sleep(0.05)
                if st["free_calls"]:
                    break
            self.assertEqual(st["free_calls"], [{"unload_models": True, "free_memory": True}])
            await sleep(0.25)
            self.assertEqual(len(st["free_calls"]), 1)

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

    async def test_ws_disconnected_does_not_false_kill_video_and_reconnects(self) -> None:
        self.comfy_state["mode"] = "ws_drop_complete"
        self.comfy_state["ws_reject"] = True
        os.environ["COMFYUI_VIDEO_STALL_TIMEOUT_SEC"] = "0.25"
        _, gw_url = await self._start_gateway("all")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with aiohttp.ClientSession() as sess:
            async with sess.post(
                f"{gw_url}/v1/videos/generations",
                headers=headers,
                json={
                    "model": "ltx-2.5-uncensored",
                    "prompt": "healthy long video while ws reconnects",
                    "async": False,
                    "response_format": "url",
                },
            ) as resp:
                body = await resp.json()
                self.assertEqual(resp.status, 200, body)
                self.assertIn("ws_lost_healthy.mp4", body["data"][0]["url"])
        self.assertEqual(self.comfy_state["interrupt_calls"], 0)
        self.assertGreaterEqual(self.comfy_state["ws_connect_attempts"], 2)

    async def test_sync_video_cancel_avoids_double_cancel(self) -> None:
        self.comfy_state["mode"] = "cancel_sync"
        os.environ["COMFYUI_VIDEO_STALL_TIMEOUT_SEC"] = "30"
        app, gw_url = await self._start_gateway("all")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with aiohttp.ClientSession() as sess:
            sync_req = asyncio.create_task(
                sess.post(
                    f"{gw_url}/v1/videos/generations",
                    headers=headers,
                    json={"model": "ltx-2.5-uncensored", "prompt": "sync cancel target", "async": False},
                )
            )
            # Wait until job is registered and submitted to ComfyUI.
            job_id = ""
            for _ in range(50):
                if app["video_jobs"]:
                    jid, rec = next(iter(app["video_jobs"].items()))
                    if rec.get("prompt_id"):
                        job_id = jid
                        break
                await asyncio.sleep(0.02)
            self.assertTrue(job_id, "sync video job was not registered")
            async with sess.delete(f"{gw_url}/v1/videos/generations/{job_id}", headers=headers) as cresp:
                cdata = await cresp.json()
                self.assertEqual(cresp.status, 200, cdata)
                self.assertEqual(cdata["status"], "cancelling")
            try:
                await asyncio.wait_for(sync_req, timeout=5.0)
            except Exception:
                pass
            # Let handler finalize cancellation.
            await asyncio.sleep(0.1)
        self.assertEqual(self.comfy_state["interrupt_calls"], 1)
        self.assertEqual(app["video_jobs"][job_id]["status"], "cancelled")

    async def test_ltx25_loras_rejected_invalid_ids_hpp_view_unauth_activity_and_qwen_edit_denoise(self) -> None:
        comfy_key_file = self.work / ".comfy_key"
        comfy_key_file.write_text("separate-comfy-secret\n", encoding="utf-8")
        _, gw_url = await self._start_gateway("all", comfy_key_file=str(comfy_key_file))
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with aiohttp.ClientSession() as sess:
            # 1. ltx25_unc rejects non-empty loras with 400.
            async with sess.post(
                f"{gw_url}/v1/videos/generations",
                headers=headers,
                json={"model": "ltx-2.5-uncensored", "prompt": "test", "loras": ["style.safetensors:0.8"]},
            ) as resp:
                self.assertEqual(resp.status, 400)

            # 2. Invalid job IDs rejected with 400.
            for bad_id in ("bad$id", "a%20b"):
                async with sess.get(f"{gw_url}/v1/videos/generations/{bad_id}", headers=headers) as resp:
                    self.assertEqual(resp.status, 400, bad_id)
                async with sess.delete(f"{gw_url}/v1/videos/generations/{bad_id}", headers=headers) as resp:
                    self.assertEqual(resp.status, 400, bad_id)

            # 3. Cross-key /view blocks HPP / path traversal and rebuilds canonical query.
            async with sess.get(f"{gw_url}/view?type=output&type=input&filename=ok.mp4", headers=headers) as resp:
                self.assertEqual(resp.status, 401)
            async with sess.get(f"{gw_url}/view?type=output&filename=sub/ok.mp4", headers=headers) as resp:
                self.assertEqual(resp.status, 401)
            async with sess.get(f"{gw_url}/view?filename=ok.mp4&subfolder=video&type=output&junk=1", headers=headers) as resp:
                self.assertEqual(resp.status, 200)
            self.assertEqual(self.comfy_state["view_queries"][-1], "filename=ok.mp4&subfolder=video&type=output")

            # 4. Unauthenticated POST /v1/chat/completions (upstream 401) does NOT refresh last_business_activity_ts.
            async with sess.get(f"{gw_url}/health") as hr0:
                ts0 = (await hr0.json())["last_business_activity_ts"]
            await asyncio.sleep(0.05)
            async with sess.post(
                f"{gw_url}/v1/chat/completions",
                headers={"Authorization": "Bearer wrong-key"},
                json={"model": "qwen4", "messages": []},
            ) as r_unauth:
                self.assertEqual(r_unauth.status, 401)
            async with sess.get(f"{gw_url}/health") as hr1:
                ts1 = (await hr1.json())["last_business_activity_ts"]
            self.assertEqual(ts0, ts1)
            async with sess.post(
                f"{gw_url}/v1/chat/completions",
                headers=headers,
                json={"model": "qwen4", "messages": []},
            ) as r_ok:
                self.assertEqual(r_ok.status, 200)
            async with sess.get(f"{gw_url}/health") as hr2:
                ts2 = (await hr2.json())["last_business_activity_ts"]
            self.assertGreater(ts2, ts1)

            # 5. Qwen native image edit without mask reports actual effective denoise=1.0.
            self.comfy_state["mode"] = "image_fast"
            tiny_png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
            async with sess.post(
                f"{gw_url}/v1/images/edits",
                headers=headers,
                json={
                    "model": "qwen-image-2.1",
                    "prompt": "make sky golden",
                    "image_b64": tiny_png_b64,
                    "denoise": 0.45,
                    "response_format": "url",
                },
            ) as eresp:
                ebody = await eresp.json()
                self.assertEqual(eresp.status, 200, ebody)
                self.assertEqual(ebody["denoise"], 1.0)
                self.assertEqual(ebody["data"][0]["denoise"], 1.0)
                self.assertEqual(eresp.headers.get("X-G4-Media-Count"), "1")

            # 6. Gateway-proxied media URL uses X-Forwarded-Proto/Host + /v1/media/view?instance=... and validates query.
            gw_fwd_headers = {
                **headers,
                "X-Forwarded-Host": "fokrupa.domob.org",
                "X-Forwarded-Proto": "https",
                "X-G4-Gateway-Instance": "media1",
            }
            async with sess.post(
                f"{gw_url}/v1/images/generations",
                headers=gw_fwd_headers,
                json={"model": "qwen-image-2.1", "prompt": "sunset", "response_format": "url"},
            ) as gresp:
                gbody = await gresp.json()
                self.assertEqual(gresp.status, 200, gbody)
                self.assertTrue(
                    gbody["data"][0]["url"].startswith("https://fokrupa.domob.org/v1/media/view?"),
                    gbody["data"][0]["url"],
                )
                self.assertIn("instance=media1", gbody["data"][0]["url"])

            # Non-H3 /v1/images/generations rejects reference image_b64 instead of silently dropping it.
            async with sess.post(
                f"{gw_url}/v1/images/generations",
                headers=headers,
                json={"model": "qwen-image-2.1", "prompt": "sunset", "image_b64": tiny_png_b64},
            ) as bad_gen:
                self.assertEqual(bad_gen.status, 400)

            async with sess.get(f"{gw_url}/v1/media/view?filename=ok.mp4&type=input", headers=headers) as bad_mv:
                self.assertEqual(bad_mv.status, 400)
            async with sess.get(f"{gw_url}/v1/media/view?filename=ok.mp4&subfolder=video&type=output", headers=headers) as ok_mv:
                self.assertEqual(ok_mv.status, 200)

    async def test_auto_prompt_compile_for_cjk_anime_models_and_fail_open(self) -> None:
        _, gw_url = await self._start_gateway("anima,illustrious,noobai,qwen_image_unc")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        self.comfy_state["mode"] = "image_fast"

        compile_calls: list[dict[str, Any]] = []
        fail_basalt = False

        async def mock_compile(_req: web.Request, raw: bytes) -> web.Response:
            if fail_basalt:
                return web.json_response({"error": "loading"}, status=503)
            body = json.loads(raw.decode("utf-8"))
            compile_calls.append(body)
            sys_txt = body["messages"][0]["content"]
            if "Anima Aesthetic" in sys_txt:
                out = '<think>keep anime style</think>\n"anime style, 2d anime illustration, 1girl on rooftop at sunset"'
            else:
                out = "1girl, solo, school uniform, pleated skirt, rooftop, sunset, anime illustration"
            return web.json_response({"id": "cmp", "choices": [{"message": {"content": out}}]})

        self.basalt_chat_handler = mock_compile

        async with aiohttp.ClientSession() as sess:
            # 1. CJK prompt targeting Anima -> compiled via local Basalt, <think>/quotes stripped, cached on repeat.
            async with sess.post(
                f"{gw_url}/v1/images/generations",
                headers=headers,
                json={"model": "anima", "prompt": "JK女高中生天台夕阳写真", "response_format": "url"},
            ) as r1:
                b1 = await r1.json()
                self.assertEqual(r1.status, 200, b1)
                self.assertTrue(b1["prompt_compiled"])
                self.assertEqual(b1["original_prompt"], "JK女高中生天台夕阳写真")
                self.assertEqual(b1["revised_prompt"], "anime style, 2d anime illustration, 1girl on rooftop at sunset")
                wf1 = self.comfy_state["prompts"][-1]["body"]["prompt"]
                self.assertEqual(wf1["6"]["inputs"]["text"], b1["revised_prompt"])
                self.assertIn("photorealistic", wf1["anima_neg"]["inputs"]["text"])
            self.assertEqual(len(compile_calls), 1)

            # Repeat identical CJK prompt hits TTL cache (no second Basalt call).
            async with sess.post(
                f"{gw_url}/v1/images/generations",
                headers=headers,
                json={"model": "anima", "prompt": "JK女高中生天台夕阳写真", "response_format": "url"},
            ) as r1b:
                b1b = await r1b.json()
                self.assertEqual(r1b.status, 200, b1b)
                self.assertTrue(b1b["prompt_compiled"])
            self.assertEqual(len(compile_calls), 1)

            # 2. CJK prompt targeting default `anime` -> routes to wai-illustrious and compiles to Danbooru tags.
            async with sess.post(
                f"{gw_url}/v1/images/generations",
                headers=headers,
                json={"model": "anime", "prompt": "傍晚天台JK百褶裙", "response_format": "url"},
            ) as r2:
                b2 = await r2.json()
                self.assertEqual(r2.status, 200, b2)
                self.assertEqual(b2["model"], "wai-illustrious")
                self.assertTrue(b2["prompt_compiled"])
                wf2 = self.comfy_state["prompts"][-1]["body"]["prompt"]
                self.assertIn("1girl, solo", wf2["6"]["inputs"]["text"])
            self.assertEqual(len(compile_calls), 2)

            # 3. raw_prompt=True bypasses compiler even on CJK + anime model.
            async with sess.post(
                f"{gw_url}/v1/images/generations",
                headers=headers,
                json={"model": "anima", "prompt": "强制透传中文", "raw_prompt": True, "response_format": "url"},
            ) as r3:
                b3 = await r3.json()
                self.assertEqual(r3.status, 200, b3)
                self.assertNotIn("prompt_compiled", b3)
                wf3 = self.comfy_state["prompts"][-1]["body"]["prompt"]
                self.assertEqual(wf3["6"]["inputs"]["text"], "强制透传中文")
            self.assertEqual(len(compile_calls), 2)

            # 4. Native Chinese model (qwen-image-2.1-uncensored) never invokes Basalt compiler.
            async with sess.post(
                f"{gw_url}/v1/images/generations",
                headers=headers,
                json={"model": "qwen-image-2.1-uncensored", "prompt": "夜市拉面霓虹灯招牌", "response_format": "url"},
            ) as r4:
                b4 = await r4.json()
                self.assertEqual(r4.status, 200, b4)
                self.assertNotIn("prompt_compiled", b4)
                wf4 = self.comfy_state["prompts"][-1]["body"]["prompt"]
                self.assertEqual(wf4["6"]["inputs"]["prompt"], "夜市拉面霓虹灯招牌")
            self.assertEqual(len(compile_calls), 2)

            # 5. Basalt 503 fails open to original prompt without breaking image generation.
            fail_basalt = True
            async with sess.post(
                f"{gw_url}/v1/images/generations",
                headers=headers,
                json={"model": "anima", "prompt": "新提示词回退测试", "response_format": "url"},
            ) as r5:
                b5 = await r5.json()
                self.assertEqual(r5.status, 200, b5)
                self.assertNotIn("prompt_compiled", b5)
                wf5 = self.comfy_state["prompts"][-1]["body"]["prompt"]
                self.assertEqual(wf5["6"]["inputs"]["text"], "新提示词回退测试")


if __name__ == "__main__":
    unittest.main()
