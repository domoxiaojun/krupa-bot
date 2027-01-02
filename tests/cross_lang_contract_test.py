#!/usr/bin/env python3
"""Cross-language Go/Python contract checks (EVAL-05), ctl_g4 prune-models protection, and EVAL-07 shell guard."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "skill" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import boot_g4  # noqa: E402
import comfy_workflows  # noqa: E402
import package_prebuilt  # noqa: E402
import rag_gateway  # noqa: E402


class CrossLangContractTests(unittest.TestCase):
    def test_eval05_active_comfy_packs_and_workflows_aligned(self) -> None:
        """Go config.go, boot_g4.py, rag_gateway.py, and comfy_workflows.py must agree on active packs & weights."""
        expected_base_packs = {"anima", "illustrious", "qwen_image_unc", "qwen_image", "noobai", "wan22_hq", "ltx25_unc",
                               "h3_image", "h3_video", "h3_ref"}
        self.assertEqual(set(boot_g4.COMFYUI_PACK_SPECS.keys()), expected_base_packs)

        # Every active workflow default weight must exist in boot_g4.COMFYUI_PACK_SPECS targets.
        all_targets = {
            Path(rel_target).name
            for specs in boot_g4.COMFYUI_PACK_SPECS.values()
            for (_repo, _hf_path, rel_target, _size) in specs
        }
        workflow_weights = [
            comfy_workflows.DEFAULT_ANIMA_UNET,
            comfy_workflows.DEFAULT_ANIMA_CLIP,
            comfy_workflows.DEFAULT_ANIMA_VAE,
            comfy_workflows.DEFAULT_ILLUSTRIOUS_CKPT,
            comfy_workflows.DEFAULT_QWEN_IMAGE_UNET,
            comfy_workflows.DEFAULT_QWEN_IMAGE_UNC_UNET,
            comfy_workflows.DEFAULT_QWEN_IMAGE_UNC_LORA,
            comfy_workflows.DEFAULT_QWEN_IMAGE_CLIP,
            comfy_workflows.DEFAULT_QWEN_IMAGE_VAE,
            comfy_workflows.DEFAULT_NOOBAI_CKPT,
            comfy_workflows.DEFAULT_LTX25_UPSCALER,
            comfy_workflows.DEFAULT_LTX25_UNC_UNET,
            comfy_workflows.DEFAULT_LTX25_UNC_CLIP,
            comfy_workflows.DEFAULT_LTX25_UNC_VIDEO_VAE,
            comfy_workflows.DEFAULT_LTX25_UNC_AUDIO_VAE,
            comfy_workflows.DEFAULT_WAN22_I2V_HIGH_FP16,
            comfy_workflows.DEFAULT_WAN22_I2V_LOW_FP16,
            comfy_workflows.DEFAULT_WAN22_CLIP,
            comfy_workflows.DEFAULT_WAN22_VAE,
            comfy_workflows.DEFAULT_WAN22_I2V_LORA_HIGH,
            comfy_workflows.DEFAULT_WAN22_I2V_LORA_LOW,
            comfy_workflows.DEFAULT_WAN22_NSFW_LORA_HIGH,
            comfy_workflows.DEFAULT_WAN22_NSFW_LORA_LOW,
            comfy_workflows.DEFAULT_WAN22_ANIME_LORA_LOW,
        ]
        for weight in workflow_weights:
            self.assertIn(weight, all_targets, f"workflow weight {weight} missing from boot_g4.COMFYUI_PACK_SPECS")

        # Parse Go config.go active pack list & verify parity.
        cfg_go = (ROOT / "internal" / "config" / "config.go").read_text(encoding="utf-8")
        for pack in expected_base_packs:
            self.assertIn(f'"{pack}"', cfg_go, f"pack {pack} missing from internal/config/config.go")

        # Verify pack expansion & 720p Wan rule parity across boot_g4.py and rag_gateway.py.
        for combo, want_720 in [
            ("h3_image,h3_video", False),
            ("wan22_hq,h3_ref", False),
            ("wan22_hq,h3_image", True),
            ("anime", True),
            ("anime_img", False),
            ("anime_silent", True),
            ("anime_audio", False),
            ("anima,illustrious,noobai,wan22_hq", True),
            ("anima,illustrious,noobai,wan22_hq,ltx25_unc", False),
            ("photo", True),
            ("adult", False),
            ("all", False),
            ("adult_omni", False),
            ("noobai,wan22_hq", True),
            ("qwen_image_unc,wan22_hq", True),
            ("qwen_image_unc,noobai,wan22_hq", False),
        ]:
            gw_packs = rag_gateway._expand_comfy_packs(combo)
            boot_packs = list(boot_g4.resolve_comfyui_packs(combo))
            self.assertEqual(set(gw_packs), set(boot_packs), f"pack expansion drift for {combo!r}: {gw_packs} vs {boot_packs}")
            self.assertEqual(
                rag_gateway._wan_portrait_720(gw_packs),
                want_720,
                f"rag_gateway._wan_portrait_720({combo!r}) mismatch",
            )

        # Verify Go cards_resources.go uses unified single-source VRAM constants (no 32G vs 22G split)
        # and aligns with boot_g4.estimate_llm_vram_gib across Qwen4 MXFP8/NVFP4 and Muse Glimmer 1.5 NVFP4.
        res_go = (ROOT / "internal" / "bot" / "cards_resources.go").read_text(encoding="utf-8")
        self.assertIn("20.0", res_go)
        self.assertIn("32.0", res_go)
        self.assertIn("57.6", res_go)
        self.assertNotIn("est.LLMVRAMGiB = 22.0", res_go)
        self.assertNotIn("est.LLMVRAMGiB = 41.0", res_go)
        self.assertEqual(boot_g4.estimate_llm_vram_gib("Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt", ""), 20.0)
        self.assertEqual(boot_g4.estimate_llm_vram_gib("Swift-Qwen4-35B-A3B-NVFP4.basalt", ""), 32.0)
        self.assertEqual(boot_g4.estimate_llm_vram_gib("Swift-Qwen4-35B-A3B-Heretic-Cyber-MXFP8-Multilingual-Fix.basalt", ""), 57.6)

        # Verify all 8 curated Go presets are covered by boot_g4 min-size & architecture checks and workflow BASALT_MODELS.
        for preset_id in (
            "cyber-mxfp8",
            "cyber-nvfp4-q8ple",
            "muse-glimmer-nvfp4",
            "muse-glimmer-unbound-nvfp4",
        ):
            self.assertIn(preset_id, {p["ID"] for p in rag_gateway.catalog.CHAT})
        self.assertIn("catalog.ChatPresets()", cfg_go)
        self.assertGreaterEqual(len(rag_gateway.catalog.CHAT), 8)
        routes = set()
        for preset in rag_gateway.catalog.CHAT:
            exact = rag_gateway.catalog.chat_route_id(preset)
            self.assertNotIn(exact, routes)
            self.assertTrue(exact.startswith(preset["Alias"] + "-"))
            self.assertIn(preset["FileName"], rag_gateway.catalog.SIZES)
            self.assertEqual(rag_gateway.catalog.chat_preset(preset["FileName"], preset["HFRepo"]), preset)
            routes.add(exact)
        wf_yml = (ROOT / ".github" / "workflows" / "build-prebuilt.yml").read_text(encoding="utf-8")
        self.assertIn("qwen4exp;museglimmer", wf_yml)
        self.assertIn(boot_g4.BASALT_MIN_COMMIT, wf_yml)
        self.assertEqual(boot_g4.resolve_effective_spec("qwen4exp", max_running=1, raw_spec=""), "32")
        self.assertEqual(boot_g4.resolve_effective_spec("museglimmer", max_running=1, raw_spec=""), "16")
        self.assertEqual(rag_gateway._infer_model_variant("Swift-Qwen4-35B-A3B-Heretic-Cyber-MXFP8-Multilingual-Fix.basalt", ""), "swift-heretic-cyber")
        self.assertEqual(rag_gateway._infer_model_variant("Muse-Glimmer-1.5-30B-NVFP4.basalt", "jesdga/Muse-Glimmer-1.5-Basalt"), "official")

        # Ensure boot_g4.py no longer misclassifies public LTX-2.5 uncensored as gated license error.
        boot_src = (SCRIPTS_DIR / "boot_g4.py").read_text(encoding="utf-8")
        self.assertNotIn('"ltx-2.5" in repo.lower()', boot_src)

        # Every COLAB_BOT_* env var emitted by Go oauth.go must be consumed by apply_model_preset.sh.
        oauth_go = (ROOT / "internal" / "colab" / "oauth.go").read_text(encoding="utf-8")
        apply_sh = (SCRIPTS_DIR / "apply_model_preset.sh").read_text(encoding="utf-8")
        go_bot_vars = set(re.findall(r'envMap\["(COLAB_BOT_[A-Z0-9_]+)"\]', oauth_go))
        self.assertTrue(go_bot_vars, "expected COLAB_BOT_* vars in internal/colab/oauth.go")
        for var_name in sorted(go_bot_vars):
            self.assertIn(var_name, apply_sh, f"{var_name} emitted by oauth.go is missing from apply_model_preset.sh")

        # .boot_ready telemetry fields must be emitted by boot_g4.py and forwarded by both ctl_g4.sh and rag_gateway.py.
        ctl_sh = (SCRIPTS_DIR / "ctl_g4.sh").read_text(encoding="utf-8")
        rag_src = (SCRIPTS_DIR / "rag_gateway.py").read_text(encoding="utf-8")
        for field in ("model_arch", "single_slot_boost", "max_running", "spec"):
            self.assertIn(f'"{field}"', boot_src, f".boot_ready field {field} missing from boot_g4.py")
            self.assertIn(f'"{field}"', ctl_sh, f".boot_ready field {field} missing from ctl_g4.sh")
            self.assertIn(f'"{field}"', rag_src, f".boot_ready field {field} missing from rag_gateway.py")

        # Wan 720p + RAG reserve parity (42.0 GiB) across Go cards_resources.go and Python boot_g4.py.
        self.assertIn("42.0", res_go, "cards_resources.go must align wan720+RAG reserve to 42.0 GiB")
        self.assertIn("42.0", boot_src, "boot_g4.py must align wan720+RAG reserve to 42.0 GiB")

        # Architecture-specific safety guards (Muse Glimmer vision/KV, single-slot override & --spec clamp).
        self.assertEqual(boot_g4.resolve_vision_mode("0", model_arch="museglimmer"), "dynamic")
        self.assertEqual(boot_g4.resolve_vision_mode("cpu", model_arch="museglimmer"), "dynamic")
        self.assertEqual(boot_g4.resolve_vision_mode("off", model_arch="museglimmer"), "off")
        self.assertEqual(boot_g4.resolve_kv_dtype("k8v5", "museglimmer"), "int8")
        self.assertEqual(boot_g4.resolve_kv_dtype("fp8", "museglimmer"), "fp8")
        self.assertEqual(boot_g4.resolve_kv_dtype("fp8", "qwen4exp"), "int8")
        self.assertEqual(boot_g4.resolve_effective_max_running(raw_max_running="16", single_slot_boost=True, warn=False), 1)
        self.assertEqual(boot_g4.resolve_effective_spec("qwen4exp", max_running=1, raw_spec="64"), "32")
        self.assertEqual(boot_g4.resolve_effective_spec("museglimmer", max_running=1, raw_spec="32"), "16")

        # Legacy prebuilt without .basalt_models marker must conservatively report qwen4exp only.
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(package_prebuilt._detect_basalt_models(Path(td)), "qwen4exp")

        # Dockerfile HEALTHCHECK must use JSON exec form so single-quoted --noproxy '*' is never glob-expanded.
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn('HEALTHCHECK', dockerfile)
        self.assertIn('CMD ["sh", "-c",', dockerfile)

    def test_comfy_install_reuses_system_torch_and_invalidates_marker(self):
        from unittest.mock import patch
        compile(boot_g4._COMFY_TORCH_PROBE, "<probe>", "exec")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            req = root / "requirements.txt"
            req.write_text("torch\ntorchvision\ntorchsde\nkornia\n")
            probe = subprocess.CompletedProcess([], 0, '{"torch":"2.14+cu130","torchvision":"0.29+cu130"}')
            with (patch.object(boot_g4, "WORK", root), patch.object(boot_g4, "COMFY_VENV", root),
                  patch.object(boot_g4, "_ensure_comfyui_repo", return_value=(root, "sha")),
                  patch.object(boot_g4, "_ensure_system_site_venv", return_value=root/"python"),
                  patch.object(boot_g4, "_probe_venv_python", return_value=probe),
                  patch.object(boot_g4, "_verify_venv_import"),
                  patch.object(boot_g4, "_pip_install_system_site") as install):
                boot_g4.ensure_comfyui_install()
                self.assertFalse(install.call_args.kwargs["prefer_uv"])
                self.assertEqual((root/".comfyui_requirements.txt").read_text().splitlines(),
                                 ["torchsde", "kornia", "av", "soundfile"])
                boot_g4.ensure_comfyui_install()
                self.assertEqual(install.call_count, 1)
                req.write_text("torch\nkornia\n")
                boot_g4.ensure_comfyui_install()
                self.assertEqual(install.call_count, 2)

    def test_h3_catalog_and_quota_contract(self) -> None:
        import itertools
        from unittest.mock import patch

        import model_catalog as cat

        for raw in ("h3_video,h3_ref", "h3_ref,h3_image,h3_video"):
            with self.assertRaises(SystemExit):
                boot_g4.resolve_comfyui_packs(raw)
            with self.assertRaises(ValueError):
                rag_gateway._expand_comfy_packs(raw)
        with self.assertRaises(ValueError):
            cat.precision("bf16:fp4:bad:fp16")
        order = ("image", "video", "encoder", "video_vae")
        profiles = [":".join(x) for x in itertools.product(*(cat.H3[k] for k in order))]
        self.assertEqual(len(profiles), 96)
        for p in profiles:
            specs = cat.pack_specs(p)
            for mode in ("h3_video", "h3_ref"):
                with patch.object(boot_g4, "COMFYUI_PACK_SPECS", specs):
                    files = boot_g4._iter_comfyui_pack_files(Path("."), "h3_image," + mode)
                    self.assertEqual(len(files), 6)  # two DiTs, shared encoder, three VAEs
                    self.assertEqual(len({x[2] for x in files}), len(files))
                    self.assertTrue(all(x[3] > 0 for x in files))
        for pack in cat.H3_PACKS:
            entry = rag_gateway.build_comfy_model_entry(pack, [pack])
            self.assertEqual(set(entry["weights"].values()),
                             {Path(x[2]).name for x in boot_g4.COMFYUI_PACK_SPECS[pack]})
        with patch.object(boot_g4, "COMFYUI_ENABLED", True):
            self.assertTrue(boot_g4._is_heavy_video_pack("h3_image"))
            self.assertFalse(boot_g4._is_wan_720_profile("wan22_hq,h3_ref"))
        with tempfile.TemporaryDirectory() as tmp, patch.object(boot_g4, "COMFYUI_ENABLED", True), \
                patch.object(boot_g4, "COMFYUI_PACKS", "h3_image,h3_video"):
            root = Path(tmp)
            for _, _, target, _ in cat.H3_ALL_FILES:
                f = root / target
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"x")
            boot_g4._prune_inactive_comfy_packs_for_space(root)
            kept = {p.relative_to(root).as_posix() for p in root.rglob("*.safetensors")}
            self.assertEqual(kept, {x[2] for k in ("h3_image", "h3_video") for x in cat.pack_specs()[k]})

    def test_eval07_shell_fixtures_no_uv_python3_recursion(self) -> None:
        """No shell test fixture may shadow python3 on PATH with `uv run` (68/68 CI failure root cause)."""
        for sh_path in sorted((ROOT / "tests").glob("*.sh")):
            non_comment = "\n".join(
                line for line in sh_path.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#")
            )
            self.assertIsNone(
                re.search(r"bin/python3.*?exec\s+uv\s+run", non_comment, re.S),
                f"{sh_path.name} defines recursive python3->uv wrapper on PATH",
            )

    def test_ctl_g4_prune_models_protects_active_model_on_real_delete(self) -> None:
        """Exercise ctl_g4.sh prune-models real deletion branch with an isolated fake colab exec."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir = tmp / "bin"
            work_dir = tmp / "work"
            bin_dir.mkdir()
            (work_dir / "logs").mkdir(parents=True)
            (work_dir / ".env").write_text(
                "COLAB_ACCOUNT=acc1\nCOLAB_SESSION=g4_test\nMODEL_NAME=active-model.basalt\n",
                encoding="utf-8",
            )
            fake_models = tmp / "remote_models"
            fake_models.mkdir()
            active_f = fake_models / "active-model.basalt"
            stale_f = fake_models / "stale-old.basalt"
            active_f.write_bytes(b"A" * 1024)
            stale_f.write_bytes(b"B" * 2048)

            # Stub colab CLI: execute stdin python locally against redirected /content/work -> fake_models.
            colab_stub = bin_dir / "colab"
            colab_stub.write_text(
                f"""#!/usr/bin/env bash
set -eu
if [[ "$*" == *" exec "* ]]; then
  code="$(cat)"
  code="${{code//\\/content\\/work/{fake_models}}}"
  exec "{sys.executable}" -B -c "$code"
fi
exit 0
""",
                encoding="utf-8",
            )
            colab_stub.chmod(0o755)

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["COLAB_WORKDIR"] = str(work_dir)
            proc = subprocess.run(
                ["bash", str(SCRIPTS_DIR / "ctl_g4.sh"), "prune-models", "acc1", "g4_test"],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertTrue(active_f.exists(), "active model must NEVER be deleted by prune-models")
            self.assertFalse(stale_f.exists(), "stale inactive .basalt should be deleted by prune-models")


if __name__ == "__main__":
    unittest.main()
