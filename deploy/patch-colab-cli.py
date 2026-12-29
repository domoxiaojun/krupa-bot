#!/usr/bin/env python3
"""Apply and verify runtime reliability & log-rotation patches to google-colab-cli / jupyter-kernel-client.

Fails loudly if upstream package text differs unexpectedly so Docker builds never
silently skip a safety fix on version upgrades.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import os
import py_compile
import site
import tempfile
import unittest
from pathlib import Path


def _replace_once(path: Path, old: str, new: str, label: str) -> None:
    _replace_once._texts = getattr(_replace_once, "_texts", {})
    key = str(path)
    text = _replace_once._texts.get(key)
    if text is None:
        text = path.read_text(encoding="utf-8")
        _replace_once._texts[key] = text
    if new in text:
        return
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{path}: expected 1 occurrence for {label!r}, found {count}")
    _replace_once._texts[key] = text.replace(old, new, 1)


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _locate_site_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    for spec_name, rel in (
        ("colab_cli", Path("colab_cli") / "commands" / "execution.py"),
        ("jupyter_kernel_client", Path("jupyter_kernel_client") / "wsclient.py"),
    ):
        spec = importlib.util.find_spec(spec_name)
        if spec and spec.submodule_search_locations:
            root = Path(next(iter(spec.submodule_search_locations)))
            if rel.parts[0] == spec_name:
                candidate = (root / Path(*rel.parts[1:])).resolve()
                if candidate.is_file():
                    return root.parent
    for sp in site.getsitepackages():
        root = Path(sp)
        if (root / "colab_cli" / "commands" / "execution.py").is_file():
            return root
    return Path(site.getsitepackages()[0])


def patch_site_packages(site_dir: Path) -> None:
    exec_py = site_dir / "colab_cli" / "commands" / "execution.py"
    common_py = site_dir / "colab_cli" / "common.py"
    wsclient_py = site_dir / "jupyter_kernel_client" / "wsclient.py"
    client_py = site_dir / "jupyter_kernel_client" / "client.py"

    http_py = site_dir / "colab_cli" / "client.py"
    targets = (exec_py, common_py, wsclient_py, client_py, http_py)
    for p in targets:
        if not p.is_file():
            raise FileNotFoundError(f"expected package file missing: {p}")

    _replace_once._texts = {}

    # 1. execution.py: bound prelude execute_code timeout & always call runtime.stop() on failure.
    _replace_once(
        exec_py,
        """    try:
        runtime.execute_code(
            "import os, warnings; "
            "warnings.filterwarnings('ignore', message='To exit: use'); "
            "os.makedirs('/content', exist_ok=True); os.chdir('/content')"
        )
    except Exception as e:
        if is_terminal_error(e):
            typer.echo(
                f"[colab] Session '{name}' appears to be lost (404/401). Cleaning up."
            )
            state.prune_session(name)
            raise typer.Exit(1)
        raise e""",
        """    try:
        _prelude_timeout = 30.0 if (timeout is None or timeout <= 0) else min(float(timeout), 30.0)
        runtime.execute_code(
            "import os, warnings; "
            "warnings.filterwarnings('ignore', message='To exit: use'); "
            "os.makedirs('/content', exist_ok=True); os.chdir('/content')",
            timeout=_prelude_timeout,
        )
    except Exception as e:
        runtime.stop()
        if is_terminal_error(e):
            typer.echo(
                f"[colab] Session '{name}' appears to be lost (404/401). Cleaning up."
            )
            state.prune_session(name)
            raise typer.Exit(1)
        raise e""",
        "exec_command prelude timeout + runtime.stop",
    )

    _replace_once(
        exec_py,
        """    try:
        runtime.execute_code(
            "import os; os.makedirs('/content', exist_ok=True); os.chdir('/content')"
        )
    except Exception as e:
        if is_terminal_error(e):
            typer.echo(
                f"[colab] Session '{name}' appears to be lost (404/401). Cleaning up."
            )
            state.prune_session(name)
            raise typer.Exit(1)
        raise e""",
        """    try:
        runtime.execute_code(
            "import os; os.makedirs('/content', exist_ok=True); os.chdir('/content')",
            timeout=30.0,
        )
    except Exception as e:
        runtime.stop()
        if is_terminal_error(e):
            typer.echo(
                f"[colab] Session '{name}' appears to be lost (404/401). Cleaning up."
            )
            state.prune_session(name)
            raise typer.Exit(1)
        raise e""",
        "repl prelude timeout + runtime.stop",
    )

    # 2. wsclient.py: daemonize WS thread, wait up to 25s with liveness abort, and stop on connect failure.
    _replace_once(
        wsclient_py,
        """        self.connection_thread = Thread(target=self._run_websocket)
        self.connection_thread.start()

        self.connection_ready.wait(timeout=self.timeout)""",
        """        self.connection_thread = Thread(target=self._run_websocket, daemon=True)
        self.connection_thread.start()

        _connect_wait = 25.0 if (self.timeout is None or self.timeout == 10) else min(max(float(self.timeout), 5.0), 30.0)
        _deadline = __import__("time").monotonic() + _connect_wait
        while not self.connection_ready.is_set():
            if self.connection_thread is None or not self.connection_thread.is_alive():
                break
            _left = _deadline - __import__("time").monotonic()
            if _left <= 0:
                break
            self.connection_ready.wait(timeout=min(0.2, _left))
        if not self.connection_ready.is_set():
            self.stop_channels()
            raise TimeoutError(f"Kernel websocket failed to connect within {_connect_wait:g}s")""",
        "wsclient daemon thread and bounded connect check",
    )

    _replace_once(
        wsclient_py,
        """        if self.connection_thread is not None and self.connection_thread.is_alive():
            self.connection_thread.join(self.timeout)""",
        """        if self.connection_thread is not None and self.connection_thread.is_alive():
            self.connection_thread.join(min(float(self.timeout or 2.0), 2.0))""",
        "wsclient bounded stop_channels join",
    )

    # 3. client.py: avoid AttributeError in KernelClient.__del__ when __init__ fails before _manager exists.
    _replace_once(
        client_py,
        """    def __del__(self) -> None:
        try:
            self.stop()""",
        """    def __del__(self) -> None:
        if not hasattr(self, "_manager"):
            return
        try:
            self.stop()""",
        "KernelClient.__del__ _manager guard",
    )

    # 4. common.py: flock-serialized RotatingFileHandler (5MB x 2) and INFO/WARNING log levels by default.
    _replace_once(
        common_py,
        """import contextlib
import logging
import os""",
        """import contextlib
import fcntl
import logging
import logging.handlers
import os""",
        "common.py logging.handlers + fcntl imports",
    )

    _replace_once(
        common_py,
        """def setup_logging(log_to_stderr: bool):
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    requests_log = logging.getLogger("urllib3")
    requests_log.setLevel(logging.DEBUG)
    requests_log.propagate = True
    # Its DEBUG output includes stdin replies to the kernel, such as passwords.
    logging.getLogger("jupyter_kernel_client").setLevel(logging.INFO)

    log_dir = os.path.expanduser("~/.config/colab-cli")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "colab.log")
    # FileHandler can't set permissions, so create the file owner-only first.
    with contextlib.suppress(OSError):
        open(log_path, "a", opener=private_opener).close()
    make_private(log_path)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(_RedactingFormatter(log_format))
    logger.addHandler(file_handler)""",
        """class _LockedRotatingFileHandler(logging.handlers.RotatingFileHandler):
    \"\"\"RotatingFileHandler serialized across concurrent colab CLI invocations.\"\"\"

    def emit(self, record):
        with contextlib.suppress(OSError):
            if self.stream is not None and os.path.exists(self.baseFilename):
                cur_st = os.stat(self.baseFilename)
                fd_st = os.fstat(self.stream.fileno())
                if (cur_st.st_dev, cur_st.st_ino) != (fd_st.st_dev, fd_st.st_ino):
                    self.stream.close()
                    self.stream = self._open()
        super().emit(record)

    def _open(self):
        stream = super()._open()
        with contextlib.suppress(OSError):
            make_private(self.baseFilename)
        return stream

    def doRollover(self):  # noqa: N802
        lock_path = f"{self.baseFilename}.lock"
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        except OSError:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                if not os.path.exists(self.baseFilename) or os.path.getsize(self.baseFilename) < self.maxBytes:
                    if self.stream:
                        self.stream.close()
                        self.stream = None
                    if not self.delay:
                        self.stream = self._open()
                    return
                super().doRollover()
                with contextlib.suppress(OSError):
                    make_private(self.baseFilename)
            except OSError:
                with contextlib.suppress(OSError):
                    if self.stream is None and not self.delay:
                        self.stream = self._open()
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)


def setup_logging(log_to_stderr: bool):
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    debug_log = os.environ.get("COLAB_DEBUG_LOG", "").strip().lower() in ("1", "true", "yes", "on")
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG if debug_log else logging.INFO)

    transport_level = logging.DEBUG if debug_log else logging.WARNING
    for noisy_logger in ("urllib3", "websocket", "requests_oauthlib", "google_auth_httplib2"):
        nlog = logging.getLogger(noisy_logger)
        nlog.setLevel(transport_level)
        nlog.propagate = True
    # Its DEBUG output includes stdin replies to the kernel, such as passwords.
    logging.getLogger("jupyter_kernel_client").setLevel(logging.INFO)

    log_dir = os.path.expanduser("~/.config/colab-cli")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "colab.log")
    # FileHandler can't set permissions, so create the file owner-only first.
    with contextlib.suppress(OSError):
        open(log_path, "a", opener=private_opener).close()
    make_private(log_path)
    file_handler = _LockedRotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=2)
    file_handler.setFormatter(_RedactingFormatter(log_format))
    logger.addHandler(file_handler)""",
        "common.py locked rotating file handler + quiet default level",
    )

    # Only expose allocation metadata. Never print URLs, response bodies or raw headers.
    anchor = '        self.logger.debug(f"Response: {response.status_code} {response.reason}")'
    _replace_once(http_py, anchor, '''        if os.getenv("COLAB_ALLOC_TRACE") == "1" and urlparse(endpoint).path.endswith("/assign"):
            import sys
            from email.utils import parsedate_to_datetime

            wait = 0
            raw = response.headers.get("Retry-After", "").strip()
            if raw and not response.ok:
                try:
                    if raw.isascii() and raw.isdecimal():
                        wait = int(raw)
                    else:
                        wait = max(0, int(parsedate_to_datetime(raw).timestamp() - time.time() + 0.999))
                except (ValueError, TypeError, OverflowError, OSError):
                    pass
            elapsed_ms = int(response.elapsed.total_seconds() * 1000)
            hint_wait = f" Retry-After: {wait}" if wait else ""
            metadata = ""
            if not response.ok and isinstance(response.text, str) and len(response.text) <= 65536:
                import json as trace_json

                try:
                    payload = trace_json.loads(self._strip_xssi_prefix(response.text))
                except (ValueError, RecursionError):
                    payload = None
                if isinstance(payload, dict):
                    outcome = payload.get("outcome")
                    if type(outcome) is int and 0 <= outcome <= 999:
                        metadata += f" outcome={outcome}"
                    # A numeric outcome alone has no documented restriction semantics.
                    error = payload.get("error")
                    error = error if isinstance(error, dict) else {}
                    details = error.get("details")
                    reasons = [payload.get("reason"), error.get("reason")]
                    if isinstance(details, list):
                        reasons.extend(item.get("reason") for item in details if isinstance(item, dict))
                    for reason in ("DENYLISTED", "QUOTA_EXCEEDED_USAGE_TIME", "TOO_MANY_ACTIVE_RUNTIMES", "ACCELERATOR_UNAVAILABLE"):
                        if reason in reasons:
                            metadata += f" reason={reason}"
                            break
                    else:
                        message = error.get("message", payload.get("message"))
                        if isinstance(message, str) and "blocked from accessing colab" in message.lower():
                            metadata += " reason=DENYLISTED"
            print(f"[alloc-http] {method} HTTP {response.status_code} elapsed_ms={elapsed_ms}{metadata}{hint_wait}", file=sys.stderr)
''' + anchor, "safe assign timing and Retry-After")

    texts = _replace_once._texts
    for p in targets:
        compile(texts.get(str(p), p.read_text(encoding="utf-8")), str(p), "exec")
    lock_file = site_dir / ".patch-colab-cli.lock"
    with open(lock_file, "a+", encoding="utf-8") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            for p in targets:
                new_text = texts.get(str(p))
                if new_text is not None and p.read_text(encoding="utf-8") != new_text:
                    _atomic_write(p, new_text)
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
    _replace_once._texts = {}
    for p in targets:
        py_compile.compile(str(p), doraise=True)


def _run_self_test() -> int:
    class _PatchTests(unittest.TestCase):
        def _make_fixture_tree(self, root: Path) -> None:
            (root / "colab_cli" / "commands").mkdir(parents=True)
            (root / "jupyter_kernel_client").mkdir(parents=True)
            (root / "colab_cli" / "client.py").write_text(
                '''import os, time
from urllib.parse import urlparse
class Client:
    def trace(self, endpoint, method, response):
        self.logger.debug(f"Response: {response.status_code} {response.reason}")
''', encoding="utf-8")
            (root / "colab_cli" / "commands" / "execution.py").write_text(
                '''def exec_command(timeout=None):
    try:
        runtime.execute_code(
            "import os, warnings; "
            "warnings.filterwarnings('ignore', message='To exit: use'); "
            "os.makedirs('/content', exist_ok=True); os.chdir('/content')"
        )
    except Exception as e:
        if is_terminal_error(e):
            typer.echo(
                f"[colab] Session '{name}' appears to be lost (404/401). Cleaning up."
            )
            state.prune_session(name)
            raise typer.Exit(1)
        raise e

def repl():
    try:
        runtime.execute_code(
            "import os; os.makedirs('/content', exist_ok=True); os.chdir('/content')"
        )
    except Exception as e:
        if is_terminal_error(e):
            typer.echo(
                f"[colab] Session '{name}' appears to be lost (404/401). Cleaning up."
            )
            state.prune_session(name)
            raise typer.Exit(1)
        raise e
''',
                encoding="utf-8",
            )
            (root / "colab_cli" / "common.py").write_text(
                '''import contextlib
import logging
import os

def setup_logging(log_to_stderr: bool):
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    requests_log = logging.getLogger("urllib3")
    requests_log.setLevel(logging.DEBUG)
    requests_log.propagate = True
    # Its DEBUG output includes stdin replies to the kernel, such as passwords.
    logging.getLogger("jupyter_kernel_client").setLevel(logging.INFO)

    log_dir = os.path.expanduser("~/.config/colab-cli")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "colab.log")
    # FileHandler can't set permissions, so create the file owner-only first.
    with contextlib.suppress(OSError):
        open(log_path, "a", opener=private_opener).close()
    make_private(log_path)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(_RedactingFormatter(log_format))
    logger.addHandler(file_handler)
''',
                encoding="utf-8",
            )
            (root / "jupyter_kernel_client" / "wsclient.py").write_text(
                '''class K:
    def start_channels(self):
        self.connection_thread = Thread(target=self._run_websocket)
        self.connection_thread.start()

        self.connection_ready.wait(timeout=self.timeout)

    def stop_channels(self):
        if self.connection_thread is not None and self.connection_thread.is_alive():
            self.connection_thread.join(self.timeout)
''',
                encoding="utf-8",
            )
            (root / "jupyter_kernel_client" / "client.py").write_text(
                '''class KernelClient:
    def __del__(self) -> None:
        try:
            self.stop()
        except BaseException as e:
            self.log.error("Failed to stop the kernel client", exc_info=e)
''',
                encoding="utf-8",
            )

        def test_alloc_trace(self) -> None:
            import contextlib
            import io
            from datetime import timedelta
            from unittest.mock import Mock, patch
            with tempfile.TemporaryDirectory() as tmp:
                sp = Path(tmp)
                self._make_fixture_tree(sp)
                patch_site_packages(sp)
                ns = {}
                exec((sp / "colab_cli" / "client.py").read_text(), ns)
                client = ns["Client"]()
                client.logger = Mock()
                resp = Mock(status_code=503, ok=False, elapsed=timedelta(seconds=2), text="")
                client._strip_xssi_prefix = lambda body: body.split("\n", 1)[-1]
                resp.headers = {}
                for body, expected in [
                    ('XSSI\n{"outcome":5,"endpoint":"private"}', ' outcome=5'),
                    ('{"error":{"details":[{"reason":"DENYLISTED"}]}}', ' reason=DENYLISTED'),
                    ('{"reason":"QUOTA_EXCEEDED_USAGE_TIME"}', ' reason=QUOTA_EXCEEDED_USAGE_TIME'),
                    ('{"message":"Account blocked from accessing Colab runtimes"}', ' reason=DENYLISTED'),
                    ('{"outcome":true,"reason":"secret","error":{"details":null}}', ''),
                    ('{"outcome":"secret","reason":{}}', ''), ('[]', ''), ('not json', ''),
                ]:
                    resp.text = body
                    out = io.StringIO()
                    with contextlib.redirect_stderr(out), patch.dict(os.environ, COLAB_ALLOC_TRACE="1"):
                        client.trace("https://example.invalid/assign?secret", "POST", resp)
                    self.assertEqual(out.getvalue().strip(), "[alloc-http] POST HTTP 503 elapsed_ms=2000" + expected)
                resp.text = ""
                for raw, expected in [("600", " Retry-After: 600"), ("Thu, 01 Jan 1970 00:01:00 GMT", " Retry-After: 60"), ("invalid", "")]:
                    resp.headers = {"Retry-After": raw}
                    out = io.StringIO()
                    with contextlib.redirect_stderr(out), patch.dict(os.environ, COLAB_ALLOC_TRACE="1"), patch("time.time", return_value=0):
                        client.trace("https://example.invalid/assign?secret", "POST", resp)
                        client.trace("https://example.invalid/assignments", "GET", resp)
                    self.assertEqual(out.getvalue().strip(), "[alloc-http] POST HTTP 503 elapsed_ms=2000" + expected)

        def test_patch_is_idempotent_and_fails_on_drift(self) -> None:
            with tempfile.TemporaryDirectory() as td:
                sp = Path(td)
                self._make_fixture_tree(sp)
                patch_site_packages(sp)
                # Idempotent second pass succeeds cleanly.
                patch_site_packages(sp)
                exec_txt = (sp / "colab_cli" / "commands" / "execution.py").read_text(encoding="utf-8")
                ws_txt = (sp / "jupyter_kernel_client" / "wsclient.py").read_text(encoding="utf-8")
                cl_txt = (sp / "jupyter_kernel_client" / "client.py").read_text(encoding="utf-8")
                cm_txt = (sp / "colab_cli" / "common.py").read_text(encoding="utf-8")
                self.assertIn("timeout=_prelude_timeout", exec_txt)
                self.assertIn("runtime.stop()", exec_txt)
                self.assertIn("daemon=True", ws_txt)
                self.assertIn("Kernel websocket failed to connect within", ws_txt)
                self.assertIn('if not hasattr(self, "_manager"):', cl_txt)
                self.assertIn("_LockedRotatingFileHandler", cm_txt)
                self.assertIn("COLAB_DEBUG_LOG", cm_txt)

                # Drift in upstream file fails loudly.
                (sp / "jupyter_kernel_client" / "client.py").write_text("class KernelClient:\n    pass\n", encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    patch_site_packages(sp)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_PatchTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site-dir", default=None, help="Target site-packages directory")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    target = _locate_site_dir(args.site_dir)
    patch_site_packages(target)
    print(f"[patch-colab-cli] patched and verified {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
