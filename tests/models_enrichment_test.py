"""Live-loopback HTTP integration tests for /v1/models and /v1/models/{id} auto-enrichment.

Runs real aiohttp servers on 127.0.0.1:0 (mock Basalt, mock llama-embed, mock llama-rerank,
mock ComfyUI, plus the real rag_gateway.build_web_app) and verifies:
  - Full Plan B + RAG enrichment, top-level `models` == `data`, zero host path leaks
  - GET/HEAD /v1/models and GET /v1/models/{id} (canonical ID, alias, weight file, URL-encoded slash, 404)
  - Auth enforcement (Bearer, x-api-key, 401 unauth) and Allowed-Host check (403)
  - Singleflight coalescing (concurrent /v1/models hits /props once)
  - Immediate cache invalidation when Basalt `created` changes (hot restart)
  - Non-blocking loading/asleep safety (skips /props while loading)
  - Fail-open isolation when /props and ComfyUI hang (>3s) -> completes in <2.0s with remaining data
  - Pure LLM mode (--disable-rag, no --comfy-url) still enriches Basalt real parameters
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skill" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import boot_g4 as boot  # noqa: E402
import comfy_workflows  # noqa: E402
import rag_gateway as gw  # noqa: E402


def _write_synthetic_basalt_v2(path: Path) -> int:
    meta_json = json.dumps(
        {
            "name": "Qwen4-35B-A3B",
            "gguf_kv": {
                "general.architecture": "qwen4exp",
                "qwen4exp.context_length": 1048576,
                "qwen4exp.block_count": 40,
                "qwen4exp.embedding_length": 2048,
                "qwen4exp.attention.head_count": 16,
                "qwen4exp.attention.head_count_kv": 2,
                "qwen4exp.expert_count": 256,
                "qwen4exp.expert_used_count": 8,
                "qwen4exp.vocab_size": 248320,
            },
        }
    ).encode("utf-8")
    meta_off = gw._BASALT_HEADER_BYTES
    total_len = meta_off + len(meta_json)
    hdr = bytearray(gw._BASALT_HEADER_BYTES)
    gw._BASALT_HEADER_STRUCT.pack_into(hdr, 0, gw._BASALT_FILE_MAGIC, 2, 3, total_len, b"\0" * 40)
    gw._BASALT_ENTRY_STRUCT.pack_into(hdr, gw._BASALT_HEADER_STRUCT.size, b"meta", meta_off, len(meta_json), b"\0" * 32, b"\0" * 16)
    gw._BASALT_ENTRY_STRUCT.pack_into(
        hdr, gw._BASALT_HEADER_STRUCT.size + gw._BASALT_ENTRY_STRUCT.size, b"vision/mmproj", meta_off, 0, b"\0" * 32, b"\0" * 16
    )
    gw._BASALT_ENTRY_STRUCT.pack_into(
        hdr, gw._BASALT_HEADER_STRUCT.size + 2 * gw._BASALT_ENTRY_STRUCT.size, b"dflash2", meta_off, 0, b"\0" * 32, b"\0" * 16
    )
    path.write_bytes(bytes(hdr) + meta_json)
    return total_len


async def _start_app(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


class ModelsEnrichmentLiveTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._runners: list[web.AppRunner] = []
        gw._BASALT_FILE_META_CACHE.clear()
        gw._INSTANCE_META_CACHE.clear()
        # Allow CI/local runs to scale simulated hang timeouts while preserving exact timeout ratios
        # (1.2s probe : 1.8s aux : 3.0s simulated hang). Default scale=1.0 is 100% identical to production.
        raw_delay = os.environ.get("MODEL_ENRICH_TEST_DELAY", "").strip()
        raw_scale = os.environ.get("TEST_DELAY_SCALE", "").strip()
        if raw_delay:
            self._delay_scale = max(0.05, min(2.0, float(raw_delay) / 3.0))
        elif raw_scale:
            self._delay_scale = max(0.05, min(2.0, float(raw_scale)))
        else:
            self._delay_scale = 1.0
        self._saved_env: dict[str, str | None] = {
            "RAG_GATEWAY_MODELS_PROBE_TIMEOUT_SEC": os.environ.get("RAG_GATEWAY_MODELS_PROBE_TIMEOUT_SEC"),
            "RAG_GATEWAY_MODELS_AUX_TIMEOUT_SEC": os.environ.get("RAG_GATEWAY_MODELS_AUX_TIMEOUT_SEC"),
        }
        if self._delay_scale != 1.0:
            os.environ["RAG_GATEWAY_MODELS_PROBE_TIMEOUT_SEC"] = f"{1.2 * self._delay_scale:.3f}"
            os.environ["RAG_GATEWAY_MODELS_AUX_TIMEOUT_SEC"] = f"{1.8 * self._delay_scale:.3f}"
        self._tmpdir = tempfile.TemporaryDirectory(prefix="gw_live_test_")
        self.work = Path(self._tmpdir.name)
        self.api_key = "test-live-secret-key-9999"
        self.key_file = self.work / ".api_key"
        self.key_file.write_text(self.api_key + "\n", encoding="utf-8")

        self.weight_name = "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt"
        self.basalt_file = self.work / self.weight_name
        self.basalt_file_size = _write_synthetic_basalt_v2(self.basalt_file)

        # Mutable upstream state so tests can simulate restarts, loading state, and hung endpoints
        self.state: dict[str, Any] = {
            "model_id": "qwen4",
            "created": 1797058000,
            "status_value": "loaded",
            "asleep": False,
            "empty_data": False,
            "kv": "nvfp4",
            "props_delay": 0.0,
            "comfy_loras_delay": 0.0,
            "comfyui_version": "0.3.99",
            "counts": {"props": 0, "status": 0, "metrics": 0, "embed_props": 0, "comfy_loras": 0},
        }

        # 1. Mock Basalt server
        b_app = web.Application()

        async def b_models(_req: web.Request) -> web.Response:
            if self.state["empty_data"]:
                return web.json_response({"object": "list", "data": [], "models": []})
            return web.json_response(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.state["model_id"],
                            "object": "model",
                            "created": self.state["created"],
                            "owned_by": "basalt",
                            "status": {"value": self.state["status_value"]},
                            "asleep": self.state["asleep"],
                            "meta": {"n_ctx": 1048576},
                            "architecture": {"input_modalities": ["text", "image", "video"], "output_modalities": ["text"]},
                            "reasoning": {"supported_efforts": ["max", "xhigh", "high", "medium", "low", "none"]},
                            "basalt": {"gpus": 1, "kv": self.state["kv"], "slots": 2, "video": True},
                            "context_length": 1048576,
                        }
                    ],
                    "models": [{"id": self.state["model_id"]}],
                }
            )

        async def b_props(_req: web.Request) -> web.Response:
            self.state["counts"]["props"] += 1
            if self.state["props_delay"] > 0:
                await asyncio.sleep(self.state["props_delay"])
            return web.json_response(
                {
                    "model_alias": self.state["model_id"],
                    "model_path": str(self.basalt_file),
                    "total_slots": 2,
                    "default_generation_settings": {
                        "n_ctx": 1048576,
                        "params": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "n_predict": -1},
                    },
                    "modalities": {"vision": True, "video": True},
                    "chat_template_caps": {
                        "supports_tool_calls": True,
                        "supports_parallel_tool_calls": True,
                        "supports_reasoning_effort": True,
                        "supports_system_role": True,
                        "supports_preserve_reasoning": True,
                    },
                    "basalt": {"version": "0.7.3", "capabilities": ["answer_now", "logprobs", "documents", "video"]},
                }
            )

        async def b_status(_req: web.Request) -> web.Response:
            self.state["counts"]["status"] += 1
            return web.json_response(
                {
                    "model": self.state["model_id"],
                    "engine": "0.7.3",
                    "context": {"native": 1048576, "max_positions": 1048576, "elastic_kv_ceiling": 2097152},
                    "concurrency": {"serving": 2, "requested": 2},
                    "structured_output": {"formats": ["json_object", "json_schema"], "constrained_decoding": True},
                    "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
                    "vision": {"enabled": True, "available": True},
                    "machine": {"gpu": {"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "total_mib": 97887.4}},
                }
            )

        async def b_metrics(_req: web.Request) -> web.Response:
            self.state["counts"]["metrics"] += 1
            return web.json_response(
                {
                    "engine": {
                        "model": self.state["model_id"],
                        "quant": "NVFP4",
                        "version": "0.7.3",
                        "commit": "35b7a4bb42",
                        "kv": self.state["kv"],
                        "batch_slots": 2,
                        "spec": 8,
                        "expert_slots": 10240,
                        "expert_total": 10240,
                        "spill": None,
                        "logit_bias": 248320,
                    },
                    "hardware_static": {"gpus": [{"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}], "cuda": "13.0"},
                }
            )

        async def b_health(_req: web.Request) -> web.Response:
            return web.json_response({"status": "ok", "loaded": True, "max_context": 1048576})

        b_app.router.add_get("/v1/models", b_models)
        b_app.router.add_get("/props", b_props)
        b_app.router.add_get("/v1/status", b_status)
        b_app.router.add_get("/metrics", b_metrics)
        b_app.router.add_get("/health", b_health)
        b_runner, self.basalt_url = await _start_app(b_app)
        self._runners.append(b_runner)

        # 2. Mock llama-embed & llama-rerank servers
        e_app = web.Application()

        async def e_models(_req: web.Request) -> web.Response:
            return web.json_response(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "qwen3-embed",
                            "object": "model",
                            "created": 1797058001,
                            "owned_by": "llamacpp",
                            "meta": {"n_ctx": 4096, "n_ctx_train": 32768, "n_embd": 2560, "n_params": 4022468096, "size": 3300000000},
                        }
                    ],
                }
            )

        async def e_props(_req: web.Request) -> web.Response:
            self.state["counts"]["embed_props"] += 1
            return web.json_response({"total_slots": 2, "model_path": str(self.work / "Qwen3-Embedding-4B-Q6_K.gguf")})

        async def ok_health(_req: web.Request) -> web.Response:
            return web.json_response({"status": "ok"})

        e_app.router.add_get("/v1/models", e_models)
        e_app.router.add_get("/props", e_props)
        e_app.router.add_get("/health", ok_health)
        e_runner, self.embed_url = await _start_app(e_app)
        self._runners.append(e_runner)

        r_app = web.Application()

        async def r_models(_req: web.Request) -> web.Response:
            return web.json_response(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "qwen3-rerank",
                            "object": "model",
                            "created": 1797058002,
                            "owned_by": "llamacpp",
                            "meta": {"n_ctx": 4096, "n_ctx_train": 32768, "n_params": 4022468096, "size": 3300000000},
                        }
                    ],
                }
            )

        async def r_props(_req: web.Request) -> web.Response:
            return web.json_response({"total_slots": 2, "model_path": str(self.work / "Qwen3-Reranker-4B-Q6_K.gguf")})

        r_app.router.add_get("/v1/models", r_models)
        r_app.router.add_get("/props", r_props)
        r_app.router.add_get("/health", ok_health)
        r_runner, self.rerank_url = await _start_app(r_app)
        self._runners.append(r_runner)

        # 3. Mock ComfyUI server
        c_app = web.Application()

        async def c_stats(_req: web.Request) -> web.Response:
            return web.json_response({"system": {"comfyui_version": self.state["comfyui_version"]}})

        async def c_diff(_req: web.Request) -> web.Response:
            return web.json_response(
                [
                    comfy_workflows.DEFAULT_QWEN_IMAGE_UNC_UNET,
                    comfy_workflows.DEFAULT_WAN22_I2V_HIGH_FP16,
                    comfy_workflows.DEFAULT_WAN22_I2V_LOW_FP16,
                ]
            )

        async def c_ckpts(_req: web.Request) -> web.Response:
            return web.json_response([comfy_workflows.DEFAULT_NOOBAI_CKPT])

        async def c_loras(_req: web.Request) -> web.Response:
            self.state["counts"]["comfy_loras"] += 1
            if self.state["comfy_loras_delay"] > 0:
                await asyncio.sleep(self.state["comfy_loras_delay"])
            return web.json_response(
                [
                    "style_a.safetensors",
                    comfy_workflows.DEFAULT_QWEN_IMAGE_UNC_LORA,
                    "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                ]
            )

        async def c_text_encoders(_req: web.Request) -> web.Response:
            return web.json_response([
                comfy_workflows.DEFAULT_QWEN_IMAGE_CLIP,
                comfy_workflows.DEFAULT_WAN22_CLIP,
            ])

        async def c_vae(_req: web.Request) -> web.Response:
            return web.json_response([comfy_workflows.DEFAULT_QWEN_IMAGE_VAE, comfy_workflows.DEFAULT_WAN22_VAE])

        async def c_upscale(_req: web.Request) -> web.Response:
            return web.json_response([])

        c_app.router.add_get("/system_stats", c_stats)
        c_app.router.add_get("/models/diffusion_models", c_diff)
        c_app.router.add_get("/models/checkpoints", c_ckpts)
        c_app.router.add_get("/models/loras", c_loras)
        c_app.router.add_get("/models/text_encoders", c_text_encoders)
        c_app.router.add_get("/models/vae", c_vae)
        c_app.router.add_get("/models/latent_upscale_models", c_upscale)
        c_runner, self.comfy_url = await _start_app(c_app)
        self._runners.append(c_runner)

        # 4. Write real instance_meta.json using boot_g4.write_instance_meta()
        orig_vals = (
            boot.MODEL_SOURCE,
            boot.MODEL_HF_REPO,
            boot.MODEL_NAME,
            boot.MODEL_ALIAS,
            boot.KV_DTYPE,
            boot.COMFYUI_PACKS,
            boot.BASALT_VRAM_RESERVE_MIB,
            boot.BASALT_RAM_RESERVE_MIB,
            boot.COMFYUI_RESERVE_VRAM,
        )
        try:
            boot.MODEL_SOURCE = "hf"
            boot.MODEL_HF_REPO = "nokeepai/Qwen4-35B-A3B-Unbound-Basalt"
            boot.MODEL_NAME = self.weight_name
            boot.MODEL_ALIAS = "qwen4"
            boot.KV_DTYPE = "nvfp4"
            boot.COMFYUI_PACKS = "adult"
            boot.BASALT_VRAM_RESERVE_MIB = 43008
            boot.BASALT_RAM_RESERVE_MIB = 24576
            self.meta_path = boot.write_instance_meta(
                self.work,
                comfy_dir=self.work / "ComfyUI",
                embed_model_path=self.work / "Qwen3-Embedding-4B-Q6_K.gguf",
                rerank_model_path=self.work / "Qwen3-Reranker-4B-Q6_K.gguf",
                rag_enabled=True,
                comfy_enabled=True,
            )
        finally:
            (
                boot.MODEL_SOURCE,
                boot.MODEL_HF_REPO,
                boot.MODEL_NAME,
                boot.MODEL_ALIAS,
                boot.KV_DTYPE,
                boot.COMFYUI_PACKS,
                boot.BASALT_VRAM_RESERVE_MIB,
                boot.BASALT_RAM_RESERVE_MIB,
                boot.COMFYUI_RESERVE_VRAM,
            ) = orig_vals

        # 5. Start full gateway (Basalt + RAG + Plan B ComfyUI)
        full_args = argparse.Namespace(
            host="127.0.0.1",
            port=0,
            basalt_url=self.basalt_url,
            embed_url=self.embed_url,
            rerank_url=self.rerank_url,
            embed_alias="qwen3-embed",
            rerank_alias="qwen3-rerank",
            disable_rag=False,
            comfy_url=self.comfy_url,
            comfy_packs="adult",
            comfy_key_file="",
            instance_meta_file=str(self.meta_path),
            api_key_file=str(self.key_file),
            allowed_hosts="127.0.0.1,localhost",
        )
        gw_runner, self.gw_url = await _start_app(gw.build_web_app(full_args))
        self._runners.append(gw_runner)

        # 6. Start pure-LLM gateway (RAG=off, ComfyUI=off)
        pure_args = argparse.Namespace(
            host="127.0.0.1",
            port=0,
            basalt_url=self.basalt_url,
            embed_url=self.embed_url,
            rerank_url=self.rerank_url,
            embed_alias="qwen3-embed",
            rerank_alias="qwen3-rerank",
            disable_rag=True,
            comfy_url="",
            comfy_packs="none",
            comfy_key_file="",
            instance_meta_file=str(self.meta_path),
            api_key_file=str(self.key_file),
            allowed_hosts="127.0.0.1,localhost",
        )
        pure_runner, self.pure_url = await _start_app(gw.build_web_app(pure_args))
        self._runners.append(pure_runner)

    async def asyncTearDown(self) -> None:
        for runner in reversed(self._runners):
            await runner.cleanup()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmpdir.cleanup()

    async def test_full_enrichment_retrieve_auth_and_cache_lifecycle(self) -> None:
        hdrs = {"Authorization": f"Bearer {self.api_key}"}
        async with aiohttp.ClientSession() as client:
            # 1. Auth & Host guard checks
            async with client.get(f"{self.gw_url}/v1/models") as r:
                self.assertEqual(r.status, 401)
            async with client.get(f"{self.gw_url}/v1/models/qwen4") as r:
                self.assertEqual(r.status, 401)
            async with client.get(f"{self.gw_url}/v1/models", headers={**hdrs, "Host": "evil.example.com"}) as r:
                self.assertEqual(r.status, 403)

            # 2. Singleflight: 6 concurrent GET /v1/models must hit Basalt /props only ONCE
            resps = await asyncio.gather(*(client.get(f"{self.gw_url}/v1/models", headers=hdrs) for _ in range(6)))
            bodies = []
            for r in resps:
                self.assertEqual(r.status, 200)
                bodies.append(await r.json())
                r.release()
            self.assertEqual(self.state["counts"]["props"], 1, "singleflight must coalesce concurrent /props probes")
            payload = bodies[0]
            self.assertEqual(payload["models"], payload["data"])
            raw_dump = json.dumps(payload)
            self.assertNotIn(str(self.work), raw_dump, "internal host filesystem path must never leak")
            self.assertNotIn(self.api_key, raw_dump, "API key must never leak")

            by_id = {m["id"]: m for m in payload["data"]}
            self.assertEqual(
                list(by_id.keys()),
                ["qwen4", "qwen3-embed", "qwen3-rerank", "qwen-image-2.1-uncensored", "noobai-xl", "wan2.2-hq", "auto"],
            )
            q = by_id["qwen4"]
            self.assertEqual(q["max_model_len"], 1048576)
            self.assertEqual(q["meta"]["n_layer"], 40)
            self.assertEqual(q["meta"]["n_expert"], 256)
            self.assertEqual(q["meta"]["elastic_kv_ceiling"], 2097152)
            self.assertEqual(q["weights"]["file"], self.weight_name)
            self.assertEqual(q["weights"]["size_bytes"], self.basalt_file_size)
            self.assertEqual(q["weights"]["quantization"], "NVFP4")
            self.assertEqual(q["weights"]["ple_quantization"], "Q8_0")
            self.assertEqual(q["weights"]["variant"], "unbound")
            self.assertEqual(q["basalt"]["kv"], "nvfp4")
            self.assertEqual(q["basalt"]["gpu_vram_total_mib"], 97887)
            self.assertEqual(q["basalt"]["vram_reserve_mib"], 43008)
            self.assertEqual(by_id["qwen3-embed"]["dimensions"], 2560)
            self.assertTrue(by_id["qwen-image-2.1-uncensored"]["comfyui"]["assets_ready"])
            self.assertEqual(by_id["wan2.2-hq"]["default_for"], ["video"])

            # 3. HEAD /v1/models + GET /v1/models/{id} (canonical, alias, weight file, x-api-key, 404)
            async with client.head(f"{self.gw_url}/v1/models", headers=hdrs) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(await r.read(), b"")
            async with client.get(f"{self.gw_url}/v1/models/qwen4", headers={"x-api-key": self.api_key}) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(await r.json(), q)
            async with client.get(f"{self.gw_url}/v1/models/qwen_image_unc", headers=hdrs) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual((await r.json())["id"], "qwen-image-2.1-uncensored")
            async with client.get(f"{self.gw_url}/v1/models/{self.weight_name}", headers=hdrs) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual((await r.json())["id"], "qwen4")
            async with client.get(f"{self.gw_url}/v1/models/does-not-exist", headers=hdrs) as r:
                self.assertEqual(r.status, 404)
                err = await r.json()
                self.assertEqual(err["error"]["code"], "model_not_found")

            # 4. Hot restart invalidation: bumping Basalt `created` refreshes immediately
            self.state["created"] = 1797059999
            self.state["kv"] = "int8"
            async with client.get(f"{self.gw_url}/v1/models/qwen4", headers=hdrs) as r:
                self.assertEqual(r.status, 200)
                q2 = await r.json()
                self.assertEqual(q2["basalt"]["kv"], "int8")
            self.assertEqual(self.state["counts"]["props"], 2)

            # 5. Loading/asleep safety: must NOT call /props while loading
            self.state["status_value"] = "loading"
            self.state["created"] = 1797060100
            props_before = self.state["counts"]["props"]
            async with client.get(f"{self.gw_url}/v1/models", headers=hdrs) as r:
                self.assertEqual(r.status, 200)
                loading_body = await r.json()
                self.assertEqual(loading_body["data"][0]["status"]["value"], "loading")
            self.assertEqual(self.state["counts"]["props"], props_before, "must skip /props while loading")

            # 6. Slow/hung /props + slow ComfyUI fail-open isolation (preserves /v1/status & /metrics)
            self.state["status_value"] = "loaded"
            self.state["created"] = 1797060200
            self.state["props_delay"] = 3.0 * self._delay_scale
            self.state["comfyui_version"] = "0.3.100"
            self.state["comfy_loras_delay"] = 3.0 * self._delay_scale
            fail_open_budget = max(0.5, 2.0 * self._delay_scale)
            t0 = time.monotonic()
            async with client.get(f"{self.gw_url}/v1/models", headers=hdrs) as r:
                elapsed = time.monotonic() - t0
                self.assertEqual(r.status, 200)
                slow_body = await r.json()
            self.assertLess(
                elapsed,
                fail_open_budget,
                f"slow /props must fail open within {fail_open_budget:.2f}s (took {elapsed:.2f}s)",
            )
            slow_q = slow_body["data"][0]
            self.assertEqual(slow_q["meta"]["elastic_kv_ceiling"], 2097152, "/v1/status data must survive slow /props")
            self.assertEqual(slow_q["meta"]["n_layer"], 40, ".basalt header via instance_meta must survive slow /props")
            self.assertEqual(slow_q["basalt"]["expert_slots"], 10240, "/metrics data must survive slow /props")
            self.assertEqual(self.state["counts"]["comfy_loras"], 2, "slow /models/loras must actually run on aux cache miss")

            # 7. Empty Basalt `data: []` must NOT trigger blocking /props
            self.state["props_delay"] = 0.0
            self.state["comfy_loras_delay"] = 0.0
            self.state["empty_data"] = True
            props_before_empty = self.state["counts"]["props"]
            async with client.get(f"{self.gw_url}/v1/models", headers=hdrs) as r:
                self.assertEqual(r.status, 200)
                empty_body = await r.json()
                self.assertNotIn("qwen4", [m["id"] for m in empty_body["data"]])
                self.assertNotIn("auto", [m["id"] for m in empty_body["data"]])
            self.assertEqual(self.state["counts"]["props"], props_before_empty, "empty data must skip /props")
            self.state["empty_data"] = False

            # 8. Pure LLM mode (RAG=off, ComfyUI=off) + URL-encoded slash ID & single-decoded `%` ID
            self.state["model_id"] = "org/custom-qwen4"
            self.state["created"] = 1797060300
            async with client.get(f"{self.pure_url}/v1/models", headers=hdrs) as r:
                self.assertEqual(r.status, 200)
                pure_body = await r.json()
                self.assertEqual([m["id"] for m in pure_body["data"]], ["org/custom-qwen4", "auto"])
                self.assertTrue(pure_body["data"][-1]["dynamic"])
                self.assertEqual(pure_body["data"][0]["meta"]["n_layer"], 40)
            async with client.get(f"{self.pure_url}/v1/models/org%2Fcustom-qwen4", headers=hdrs) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual((await r.json())["id"], "org/custom-qwen4")

            self.state["model_id"] = "foo%20bar"
            self.state["created"] = 1797060400
            async with client.get(f"{self.pure_url}/v1/models/foo%2520bar", headers=hdrs) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual((await r.json())["id"], "foo%20bar")
            # 9. Missing secondary VAE weight must report assets_ready=False
            missing_vae = gw.build_comfy_model_entry(
                "qwen_image_unc",
                ["qwen_image_unc"],
                comfy_probe={
                    "diffusion_models": [comfy_workflows.DEFAULT_QWEN_IMAGE_UNC_UNET],
                    "text_encoders": [comfy_workflows.DEFAULT_QWEN_IMAGE_CLIP],
                    "vae": [],
                },
            )
            self.assertFalse(missing_vae["comfyui"]["assets_ready"])

            # 10. Anime-max packs expose Anima v1.1, WAI v17, NoobAI-XL, and Wan 2.2 bundled LoRA presets cleanly.
            anime_silent_packs = gw._expand_comfy_packs("anime_silent")
            self.assertEqual(anime_silent_packs, ["anima", "illustrious", "noobai", "wan22_hq"])
            anima_entry = gw.build_comfy_model_entry("anima", anime_silent_packs)
            wai_entry = gw.build_comfy_model_entry("illustrious", anime_silent_packs)
            noob_entry = gw.build_comfy_model_entry("noobai", anime_silent_packs)
            wan_entry = gw.build_comfy_model_entry("wan22_hq", anime_silent_packs)
            self.assertEqual(anima_entry["id"], "anima")
            self.assertEqual(wai_entry["id"], "wai-illustrious")
            self.assertIn("anime", wai_entry["aliases"])
            self.assertEqual(wai_entry["default_for"], ["image"])
            self.assertNotIn("anime", anima_entry["aliases"])
            self.assertNotIn("anime", noob_entry["aliases"])
            self.assertTrue(anima_entry["capabilities"]["auto_translate_zh"])
            self.assertTrue(wai_entry["capabilities"]["auto_translate_zh"])
            self.assertEqual(wan_entry["parameters"]["default_size"], "720x1280")
            self.assertIn("anime_nsfw", wan_entry["parameters"]["lora_presets"])
            self.assertEqual(
                wan_entry["parameters"]["bundled_loras"]["nsfw_high"],
                comfy_workflows.DEFAULT_WAN22_NSFW_LORA_HIGH,
            )

            # 11. Effort & vision enrichment parity + top-level Magpie/Codex compat fields + dynamic vision sleep fallback + audio task/aliases
            self.assertEqual(
                q["reasoning"]["supported_efforts"],
                ["max", "xhigh", "high", "medium", "low", "none"],
            )
            self.assertEqual(
                q["supported_reasoning_levels"],
                ["none", "low", "medium", "high", "xhigh", "max"],
            )
            self.assertEqual(q["input_modalities"], ["text", "image", "video"])
            self.assertEqual(q["output_modalities"], ["text"])
            self.assertTrue(q["supports_images"])
            self.assertEqual(q["supported_endpoints"], q["endpoints"])
            self.assertTrue(q["capabilities"]["reasoning_effort"])
            self.assertIn("reasoning_effort", q["supported_parameters"])
            self.assertIn("tools", q["supported_parameters"])

            # Dynamic vision while idle/unloaded (/props vision=False, /v1/status available=False) must still advertise image input.
            asleep_muse = gw.enrich_basalt_model_entry(
                {"id": "muse-glimmer", "object": "model", "asleep": True},
                props={
                    "model_alias": "muse-glimmer",
                    "modalities": {"vision": False},
                    "chat_template_caps": {
                        "supports_reasoning_effort": True,
                        "reasoning_effort_levels": ["low", "medium", "high", "xhigh"],
                    },
                },
                status={"vision": {"enabled": True, "mode": "dynamic", "available": False}},
                instance_meta={"basalt": {"alias": "muse-glimmer", "vision_mode": "dynamic"}},
                file_meta={"has_vision_mmproj": True},
            )
            self.assertTrue(asleep_muse["capabilities"]["vision"])
            self.assertTrue(asleep_muse["supports_images"])
            self.assertEqual(asleep_muse["input_modalities"], ["text", "image"])
            self.assertEqual(asleep_muse["output_modalities"], ["text"])
            self.assertIn("image", asleep_muse["architecture"]["input_modalities"])
            self.assertEqual(asleep_muse["reasoning"]["supported_efforts"], ["xhigh", "high", "medium", "low"])
            self.assertEqual(asleep_muse["supported_reasoning_levels"], ["low", "medium", "high", "xhigh"])
            self.assertIn("/v1/responses", asleep_muse["supported_endpoints"])

            # Explicit --vision off must strip image modality and report supports_images=False.
            off_muse = gw.enrich_basalt_model_entry(
                {"id": "muse-glimmer", "object": "model", "architecture": {"input_modalities": ["text", "image"]}},
                instance_meta={"basalt": {"alias": "muse-glimmer", "vision_mode": "off"}},
                file_meta={"has_vision_mmproj": True},
            )
            self.assertFalse(off_muse["capabilities"]["vision"])
            self.assertFalse(off_muse["supports_images"])
            self.assertEqual(off_muse["input_modalities"], ["text"])

            # Non-chat models expose top-level type + modalities for client auto-sorting (image/video/embedding/rerank/speech/transcription).
            self.assertEqual(anima_entry["type"], "image")
            self.assertEqual(anima_entry["output_modalities"], ["image"])
            self.assertEqual(wan_entry["type"], "video")
            self.assertEqual(wan_entry["output_modalities"], ["video"])
            self.assertEqual(by_id["qwen3-embed"]["type"], "embedding")
            self.assertEqual(by_id["qwen3-embed"]["output_modalities"], ["embedding"])
            self.assertEqual(by_id["qwen3-rerank"]["type"], "rerank")
            self.assertEqual(by_id["qwen3-rerank"]["output_modalities"], ["scores"])

            tts_entry = gw.build_audio_model_entry("qwen3-tts")
            asr_entry = gw.build_audio_model_entry("qwen3-asr")
            self.assertEqual(tts_entry["task"], "text_to_speech")
            self.assertEqual(tts_entry["type"], "speech")
            self.assertEqual(tts_entry["output_modalities"], ["audio"])
            self.assertIn("tts-1", tts_entry["aliases"])
            self.assertEqual(asr_entry["task"], "speech_to_text")
            self.assertEqual(asr_entry["type"], "transcription")
            self.assertEqual(asr_entry["input_modalities"], ["audio"])
            self.assertIn("whisper-1", asr_entry["aliases"])


if __name__ == "__main__":
    unittest.main()
