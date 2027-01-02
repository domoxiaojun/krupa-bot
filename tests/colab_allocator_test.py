"""Offline allocation replay. No real Google calls or CLI account files."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skill" / "scripts"))
import colab_allocator as mod  # noqa: E402


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "allocation_request.json"
        self.api = Mock()
        self.api.live.return_value = []
        self.api.lookup.return_value = NS(token="not-logged")
        self.gpu = NS(
            endpoint="machine",
            accelerator=NS(value="G4"),
            runtime_proxy_info=NS(url="https://machine.invalid/", token="not-logged"),
        )
        self.output = io.StringIO()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(self.output))
        stack.enter_context(patch.object(mod.time, "sleep"))

    def tearDown(self):
        self.assertNotIn("not-logged", self.output.getvalue())
        if self.path.exists():
            self.assertNotIn("not-logged", self.path.read_text())
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def alloc(self, account="acc2", project="", window=0):
        return mod.Allocator(
            self.api, self.path, account, "g4_demo", project=project, window=window
        )

    def runtime(self):
        name = "runtimes/g4-" + json.loads(self.path.read_text())["request"]
        return dict(
            name=name,
            runtimeSpec=mod.SPEC,
            connectionInfo=dict(url="https://machine.invalid"),
        )

    def spec(self):
        return dict(runtimeSpecs=[dict(key=mod.SPEC, eligible=True)])

    def test_queries_never_create_runtimes(self):
        api = mod.Google.__new__(mod.Google)
        api.client = Mock()
        api.project = "sample-1234"
        http = api.client.session.request
        http.return_value.status_code = 200
        http.return_value.json.return_value = self.spec()
        self.assertEqual(
            mod.Allocator(api, self.path, "acc2", "g4_demo", api.project).run(
                "public", "probe"
            ),
            0,
        )
        api.public("runtimes")
        self.assertEqual(
            [c.args[:2] for c in http.call_args_list],
            [("GET", mod.PUBLIC + "runtimespecs"), ("GET", mod.PUBLIC + "runtimes")],
        )
        self.assertFalse(self.path.exists())
        for call in http.call_args_list:
            self.assertIsNone(call.kwargs["json"])
            self.assertEqual(call.kwargs["headers"]["X-Goog-User-Project"], api.project)
        with self.assertRaises(ValueError):
            api.create_runtime("invalid")
        self.assertEqual(http.call_count, 2)
        request = str(mod.uuid.uuid4())
        http.return_value.elapsed.total_seconds.return_value = 0.25
        api.create_runtime(request)
        self.assertEqual(http.call_args.args[:2], ("POST", mod.PUBLIC + "runtimes"))
        self.assertEqual(
            http.call_args.kwargs["params"],
            dict(requestId=request, runtimeId="g4-" + request),
        )
        self.assertEqual(http.call_args.kwargs["json"], {"runtimeSpec": mod.SPEC})

    def test_public_restart_same_operation_only_one_post(self):
        self.api.public.side_effect = [self.spec(), KeyboardInterrupt()]
        self.api.create_runtime.return_value = dict(name="operations/abc")
        with self.assertRaises(KeyboardInterrupt):
            self.alloc().run("auto")
        self.assertEqual(
            json.loads(self.path.read_text())["operation"], "operations/abc"
        )
        self.api.public.side_effect = [{}, dict(done=True, response=self.runtime())]
        self.api.live.return_value = [self.gpu]
        self.assertEqual(self.alloc().run("auto"), 0)
        self.assertEqual(
            [call.args[0] for call in self.api.public.call_args_list],
            ["runtimespecs"] + ["operations/abc:wait"] * 3,
        )
        self.api.register.assert_called_once_with("g4_demo", self.gpu)
        self.api.create_runtime.assert_called_once()
        self.api.submit.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_lost_create_response_only_reads_exact_id(self):
        self.api.create_runtime.side_effect = TimeoutError()
        self.api.public.side_effect = [self.spec(), mod.Refusal(404, "UNKNOWN")]
        with self.assertRaises(mod.Refusal):
            self.alloc().run("auto")
        self.assertTrue(self.path.exists())
        with self.assertRaisesRegex(mod.Refusal, "IDENTITY_MISMATCH"):
            self.alloc(account="other").run("auto")
        with self.assertRaisesRegex(mod.Refusal, "IDENTITY_MISMATCH"):
            self.alloc(project="other").run("auto")
        runtime = self.runtime()
        self.api.public.side_effect = [runtime]
        self.api.live.return_value = [self.gpu]
        self.assertEqual(self.alloc().run("auto", "settle"), 0)
        self.assertEqual(
            [c.args[0] for c in self.api.public.call_args_list],
            ["runtimespecs", runtime["name"], runtime["name"]],
        )

    def test_wait_denied_preserves_identity(self):
        self.api.create_runtime.return_value = dict(name="operations/abc")
        self.api.public.side_effect = [self.spec(), mod.Refusal(403, "DENYLISTED")]
        with self.assertRaises(mod.Refusal):
            self.alloc().run("auto")
        self.assertTrue(self.path.exists())
        self.api.submit.assert_not_called()

    def test_operation_reason_not_just_code(self):
        for why, rc in [
            ("NO_RUNTIMES", mod.RETRY),
            ("TOO_MANY_ACTIVE_RUNTIMES", mod.PAUSE),
            ("DENYLISTED", mod.PAUSE),
            ("QUOTA_EXCEEDED_USAGE_TIME", mod.PAUSE),
        ]:
            self.api.public.return_value = self.spec()
            self.api.create_runtime.return_value = dict(
                done=True, error=dict(code=9, details=[dict(reason=why)])
            )
            self.assertEqual(self.alloc().run("public"), rc)
            self.assertIn(why, self.output.getvalue())
            self.assertFalse(self.path.exists())
        self.api.submit.assert_not_called()

    def test_probe_and_fallback_never_allocate(self):
        self.api.public.side_effect = mod.Refusal(403, "SERVICE_DISABLED")
        self.assertEqual(self.alloc().run("auto", "probe"), 0)
        self.api.check_eligibility.assert_called_once()
        for mode, project in [("auto", "configured"), ("public", "")]:
            with self.assertRaises(mod.Refusal):
                self.alloc(project=project).run(mode)
        self.api.public.side_effect = [dict(runtimeSpecs=[])]
        with self.assertRaisesRegex(mod.Refusal, "NOT_ELIGIBLE"):
            self.alloc().run("auto")
        self.api.submit.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_delayed_tunnel_assignment_same_nbh(self):
        for error in (
            mod.Refusal(503, "UNKNOWN"),
            mod.Refusal(412, "UNKNOWN"),
            TimeoutError(),
        ):
            self.api.reset_mock()
            self.api.lookup.side_effect = [
                NS(token="not-logged"),
                NS(token="not-logged"),
                self.gpu,
            ]
            self.api.submit.side_effect = error
            self.api.live.side_effect = [[], [], [self.gpu]]
            self.assertEqual(self.alloc(window=30).run("tunnel"), 0)
            self.api.submit.assert_called_once()
            self.assertEqual(
                {c.args[0] for c in self.api.lookup.call_args_list},
                {self.api.submit.call_args.args[0]},
            )
            self.api.register.assert_called_once_with("g4_demo", self.gpu)

    def test_occupied_or_unverified_is_not_ours(self):
        self.api.live.return_value = [self.gpu]
        with self.assertRaisesRegex(mod.Refusal, "FOREIGN_SESSION"):
            self.alloc().run("tunnel")
        self.api.submit.assert_not_called()
        self.api.submit.side_effect = TimeoutError()
        self.api.live.side_effect = [[], [self.gpu]]
        with self.assertRaisesRegex(mod.Refusal, "UNVERIFIED_SESSION"):
            self.alloc().run("tunnel")
        self.api.register.assert_not_called()
        self.assertTrue(self.path.exists())

    def test_recover_failed_registration_not_another_create(self):
        self.api.submit.return_value = self.gpu
        self.api.live.side_effect = [[], [self.gpu], [self.gpu]]
        self.api.register.side_effect = [OSError(), None]
        with self.assertRaises(OSError):
            self.alloc().run("tunnel")
        self.assertEqual(self.alloc().run("tunnel"), 0)
        self.api.submit.assert_called_once()

    def test_stop_cannot_allocate_and_wrong_gpu_cannot_bind(self):
        self.assertEqual(self.alloc().run("auto", "settle"), mod.RETRY)
        self.api.public.assert_not_called()
        self.api.submit.return_value = self.gpu
        self.gpu.accelerator.value = "L4"
        self.api.live.side_effect = [[], [self.gpu]]
        with self.assertRaisesRegex(mod.Refusal, "GPU_MISMATCH"):
            self.alloc().run("tunnel")
        self.api.register.assert_not_called()

    def test_budget_blocks_create_but_not_recovery(self):
        with patch.dict(mod.os.environ, {"COLAB_ALLOC_MAX_POSTS_4H": "1"}):
            self.api.submit.side_effect = TimeoutError()
            self.api.lookup.side_effect = [
                NS(token="mock"),
                OSError(),
                NS(token="mock"),
                NS(token="mock"),
            ]
            with self.assertRaises(OSError):
                self.alloc().run("tunnel")
            self.assertEqual(self.alloc().run("tunnel"), mod.RETRY)
            with self.assertRaisesRegex(mod.Refusal, "LOCAL_BUDGET_4H"):
                self.alloc().run("tunnel")
            self.api.submit.assert_called_once()
            self.assertIn("history=0/1", self.output.getvalue())

    def test_incomplete_public_wait_never_resubmits(self):
        self.api.public.return_value = self.spec()
        self.api.create_runtime.return_value = dict(name="operations/job")
        with patch.object(mod.time, "monotonic", side_effect=[0, 201]):
            self.assertEqual(self.alloc().run("auto"), mod.RETRY)
        self.assertTrue(self.path.exists())
        self.api.public.side_effect = [mod.Refusal(429, "RATE_LIMIT_EXCEEDED")]
        with self.assertRaises(mod.Refusal):
            self.alloc().run("auto")
        self.assertTrue(self.path.exists())
        self.assertEqual(self.api.public.call_args.args[0], "operations/job:wait")

    def test_failed_project_does_not_switch_backends(self):
        self.api.public.side_effect = mod.Refusal(403, "USER_PROJECT_DENIED")
        with self.assertRaises(mod.Refusal):
            self.alloc().run("auto")
        self.api.submit.assert_not_called()

    def test_lost_lookup_does_not_post(self):
        self.api.submit.side_effect = TimeoutError()
        self.api.lookup.side_effect = [
            NS(token="not-logged"),
            OSError(),
            NS(token="not-logged"),
        ]
        with self.assertRaises(OSError):
            self.alloc().run("tunnel")
        self.assertTrue(self.path.exists())
        self.assertEqual(self.alloc().run("auto"), mod.RETRY)
        self.api.submit.assert_called_once()
        self.assertFalse(self.path.exists())
