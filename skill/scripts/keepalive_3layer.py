#!/usr/bin/env python3
"""Three-layer non-intrusive Colab keepalive for Google Colab G4 runtimes.

Maintains all three independent Colab liveness layers without opening SSH
or polluting kernel execution history:
  1. TFE keep-alive endpoint: GET /tun/m/<endpoint>/keep-alive/?authuser=0
  2. Runtime Proxy Token refresh (exclusive-locked StateStore update <=15m expiry)
  3. Jupyter Kernel silent heartbeat (skip if busy; else silent execute "pass")

Supports both single-account `google-colab-cli` and multi-account `colab-ext`.
Only Python stdlib is required at import time; runtime Colab operations reuse
`google-colab-cli`'s own Python environment.
"""
from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import os
import queue
import re
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from unittest import mock

_BEARER_RE = re.compile(r"(?i)(bearer\s+)[^\s\"']+")
_QUERY_TOKEN_RE = re.compile(
    r"(?i)(\b(?:access_token|id_token|refresh_token|api_key|token|key)=)[^&\s\"'#]+"
)
_TOKEN_RE = re.compile(
    r"(?:eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]*|ya29\.[A-Za-z0-9_.-]{12,}|[A-Za-z0-9_=-]{36,})"
)

_DEFAULT_TUN_ENDPOINT = "/tun/m"
_DEFAULT_ACCEPT_JSON = ("Accept", "application/json")
_DEFAULT_AGENT_HEADER = ("X-Colab-Client-Agent", "colab-cli")


def redact_secrets(text: str) -> str:
    """Mask bearer tokens, JWTs, query tokens, and long credential-like strings from log output."""
    if not text:
        return ""
    masked = _BEARER_RE.sub(r"\1<redacted>", str(text))
    masked = _QUERY_TOKEN_RE.sub(r"\1<redacted>", masked)
    return _TOKEN_RE.sub("<redacted>", masked)


def _is_auth_error(exc: BaseException) -> bool:
    """Return True when `exc` represents OAuth RefreshError or HTTP 401/403 authentication failure."""
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ in ("RefreshError", "DefaultCredentialsError"):
            return True
        resp = getattr(cur, "response", None)
        code = (
            getattr(resp, "status_code", None)
            or getattr(cur, "status_code", None)
            or getattr(cur, "code", None)
        )
        if code in (401, 403):
            return True
        low = f"{type(cur).__name__}: {cur}".lower()
        if any(
            tok in low
            for tok in (
                "refresherror",
                "invalid_grant",
                "expired or revoked",
                "not authenticated",
                "unauthenticated",
                "401 client error",
                "403 client error",
                "http 401",
                "http 403",
                "status_code=401",
                "status_code=403",
            )
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _should_bypass_proxy(host: str) -> bool:
    """Return True for localhost, loopback, RFC1918 private, or link-local IP literals."""
    h = (host or "").strip().lower().strip("[]")
    if not h:
        return False
    if h == "localhost" or h.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local)
    except ValueError:
        return False


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _probe_health(health_url: str, timeout: float) -> str:
    if not health_url:
        return "skipped"
    import urllib.error
    import urllib.parse
    import urllib.request

    req = urllib.request.Request(
        health_url,
        method="GET",
        headers={"User-Agent": "colab-g4-keepalive/1.0"},
    )
    parsed = urllib.parse.urlsplit(health_url)
    host = (parsed.hostname or "").lower()
    use_noproxy = _should_bypass_proxy(host)
    try:
        if use_noproxy:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            resp_ctx = opener.open(req, timeout=min(timeout, 10.0))
        else:
            resp_ctx = urllib.request.urlopen(req, timeout=min(timeout, 10.0))  # noqa: S310
        with resp_ctx as resp:
            return str(resp.status)
    except urllib.error.HTTPError as exc:
        return str(exc.code)
    except Exception as exc:  # noqa: BLE001
        return f"err:{type(exc).__name__}"


def _open_store_and_context(
    stack: contextlib.ExitStack,
    account: Optional[str],
    explicit_oauth_config: Optional[str],
) -> tuple[str, str, Any]:
    """Wire colab-ext account context if installed, else fall back to core CLI."""
    from colab_cli.state import StateStore

    sessions_file: Optional[str] = None
    oauth_cfg = explicit_oauth_config
    resolved_acct = account or "default"

    # Importing colab_cli.cli triggers colab-ext .pth registration if present.
    with contextlib.suppress(Exception):
        import colab_cli.cli  # noqa: F401

    try:
        from colab_ext import accounts, cli_hooks  # type: ignore[import-not-found]

        with contextlib.suppress(Exception):
            cli_hooks._patch_auth()
        acct, _ = accounts.resolve_account(explicit=account or None)
        stack.enter_context(
            accounts.account_context(acct, source="keepalive", non_interactive=True)
        )
        resolved_acct = acct
        sessions_file = accounts.sessions_path(acct)
        if not oauth_cfg:
            acct_oauth = accounts.oauth_config_path(acct)
            if os.path.exists(acct_oauth):
                oauth_cfg = acct_oauth
    except ImportError:
        pass

    if not oauth_cfg:
        oauth_cfg = os.path.expanduser("~/.colab-cli-oauth-config.json")

    store = StateStore(sessions_file) if sessions_file else StateStore()
    return resolved_acct, oauth_cfg, store


def _refresh_session_token(
    store: Any,
    session_name: str,
    by_ep: dict[str, Any],
    refresh_margin_min: int,
    now: Optional[datetime] = None,
) -> tuple[Optional[Any], str]:
    """Verify session against remote assignments and refresh expiring proxy token."""
    now_utc = _ensure_utc(now or datetime.now(timezone.utc))
    margin = timedelta(minutes=refresh_margin_min)
    token_state = "kept"

    with store._lock_exclusive() as f:
        sessions = store._load_raw(f)
        s = sessions.get(session_name)
        if s is None:
            return None, "local_missing"
        remote = by_ep.get(s.endpoint)
        if remote is None:
            return None, "remote_missing"

        exp = _ensure_utc(s.token_expires_at) if s.token_expires_at else None
        if exp is None or (exp - now_utc) <= margin:
            info = remote.runtime_proxy_info
            s.token = info.token
            s.url = info.url
            s.token_expires_at = info.expires_at()
            sessions[session_name] = s
            store._save_raw(f, sessions)
            token_state = "refreshed"

        return s, token_state


def _ping_tfe(
    auth_sess: Any,
    domain: str,
    tun_endpoint: str,
    endpoint: str,
    headers: dict[str, str],
    timeout: float,
) -> tuple[str, bool]:
    """Layer 1: Refresh TFE frontend LastActiveTime via /keep-alive/."""
    url = f"{domain.rstrip('/')}{tun_endpoint}/{endpoint}/keep-alive/"
    req_headers = {"X-Colab-Tunnel": "Google", **headers}
    try:
        resp = auth_sess.get(
            url,
            params={"authuser": "0"},
            headers=req_headers,
            timeout=timeout,
        )
        try:
            status_int = int(resp.status_code)
            return str(status_int), 200 <= status_int < 300
        finally:
            if callable(getattr(resp, "close", None)):
                with contextlib.suppress(Exception):
                    resp.close()
    except Exception as exc:  # noqa: BLE001
        return f"err:{type(exc).__name__}", False


def _ping_kernel(
    session_obj: Any,
    runtime_cls: Any,
    requests_mod: Any,
    timeout: float,
) -> tuple[str, bool]:
    """Layer 3: Skip busy kernels; otherwise send silent execute('pass')."""
    kernel_id = getattr(session_obj, "kernel_id", None)
    if not kernel_id:
        return "no_kernel", False

    base_url = session_obj.url.rstrip("/")
    k_headers = {
        "X-Colab-Runtime-Proxy-Token": session_obj.token,
        "X-Colab-Client-Agent": "colab-cli",
    }
    try:
        k_resp = requests_mod.get(
            f"{base_url}/api/kernels/{kernel_id}",
            headers=k_headers,
            timeout=timeout,
        )
        try:
            k_status = int(k_resp.status_code)
            if k_status != 200:
                return f"http_{k_status}", False
            raw_info = k_resp.json()
            k_info = raw_info if isinstance(raw_info, dict) else {}
        finally:
            if callable(getattr(k_resp, "close", None)):
                with contextlib.suppress(Exception):
                    k_resp.close()
        if k_info.get("execution_state") == "busy":
            return "busy_skip", True

        rt = runtime_cls(
            session_obj.url,
            session_obj.token,
            kernel_id=kernel_id,
            session_id=getattr(session_obj, "session_id", None),
        )
        try:
            ws = rt.kernel_client._manager.client
            ready = getattr(ws, "connection_ready", None)
            if ready is not None and callable(getattr(ready, "is_set", None)) and not ready.is_set():
                return "ws_not_ready", False
            mid = ws.execute("pass", silent=True, store_history=False, allow_stdin=False)
            deadline = time.monotonic() + timeout
            status = "timeout"
            while time.monotonic() < deadline:
                try:
                    msg = ws.get_shell_msg(timeout=1.0)
                    if msg.get("parent_header", {}).get("msg_id") == mid:
                        status = msg.get("content", {}).get("status", "unknown")
                        break
                except (TimeoutError, queue.Empty):
                    continue
                except Exception as exc:  # noqa: BLE001
                    ename = type(exc).__name__.lower()
                    if "empty" in ename or "timeout" in ename:
                        continue
                    status = f"err:{type(exc).__name__}"
                    break
            return status, status == "ok"
        finally:
            rt.stop(shutdown_kernel=False)
    except Exception as exc:  # noqa: BLE001
        return f"err:{type(exc).__name__}", False


def run_keepalive_cycle(
    *,
    account: Optional[str],
    session_name: str,
    health_url: Optional[str] = None,
    refresh_margin_min: int = 15,
    timeout: float = 15.0,
    auth_mode: str = "oauth2",
    oauth_config: Optional[str] = None,
) -> tuple[int, dict[str, Any]]:
    """Run one 3-layer keepalive cycle.

    Returns (exit_code, redacted_result_dict):
      0 -> session verified active and TFE core heartbeat succeeded
      1 -> transient/network/error or TFE heartbeat failed
      2 -> confirmed missing locally or in remote Colab assignments
      3 -> idle standby (no local session entry)
      4 -> account not registered or not authenticated
    """
    import requests
    from colab_cli import client as colab_client
    from colab_cli.auth import AuthProvider, get_credentials
    from colab_cli.runtime import ColabRuntime

    provider = AuthProvider.ADC if auth_mode.lower() == "adc" else AuthProvider.OAUTH2
    tun_ep = getattr(colab_client, "TUN_ENDPOINT", _DEFAULT_TUN_ENDPOINT)
    accept_hdr = getattr(
        colab_client,
        "ACCEPT_JSON_HEADER",
        {"key": _DEFAULT_ACCEPT_JSON[0], "value": _DEFAULT_ACCEPT_JSON[1]},
    )
    agent_hdr = getattr(
        colab_client,
        "COLAB_CLIENT_AGENT_HEADER",
        {"key": _DEFAULT_AGENT_HEADER[0], "value": _DEFAULT_AGENT_HEADER[1]},
    )
    common_headers = {
        accept_hdr["key"]: accept_hdr["value"],
        agent_hdr["key"]: agent_hdr["value"],
    }

    resolved_acct = account or "default"
    try:
        with contextlib.ExitStack() as stack:
            try:
                resolved_acct, oauth_cfg, store = _open_store_and_context(
                    stack, account, oauth_config
                )
            except Exception as exc:  # noqa: BLE001
                low = str(exc).lower()
                if (
                    type(exc).__name__ == "AccountError"
                    or "not found" in low
                    or "colab account add" in low
                ):
                    return 4, {
                        "ok": False,
                        "status": "unauthenticated",
                        "reason": "account_not_registered",
                        "account": resolved_acct,
                        "session": session_name,
                        "error": f"account {resolved_acct!r} not registered/logged in; run /login {resolved_acct}",
                    }
                raise
            with store._lock_shared() as f:
                raw_sessions = store._load_raw(f) if f is not None else {}
            if session_name not in raw_sessions:
                return 3, {
                    "ok": False,
                    "status": "idle_no_session",
                    "reason": "no_local_session",
                    "account": resolved_acct,
                    "session": session_name,
                }
            try:
                auth_sess = get_credentials(oauth_cfg, provider=provider)
            except EOFError as exc:
                return 4, {
                    "ok": False,
                    "status": "unauthenticated",
                    "account": resolved_acct,
                    "session": session_name,
                    "error": f"account not logged in; run /login ({exc})",
                }
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                if _is_auth_error(exc) or "eof" in msg.lower():
                    return 4, {
                        "ok": False,
                        "status": "unauthenticated",
                        "account": resolved_acct,
                        "session": session_name,
                        "error": f"account not logged in; run /login ({redact_secrets(msg)})",
                    }
                raise
            if callable(getattr(auth_sess, "close", None)):
                stack.callback(auth_sess.close)
            prod = colab_client.Prod()
            try:
                assignments = colab_client.Client(prod, auth_sess).list_assignments()
            except Exception as exc:  # noqa: BLE001
                if _is_auth_error(exc):
                    return 4, {
                        "ok": False,
                        "status": "unauthenticated",
                        "reason": "auth_expired_or_denied",
                        "account": resolved_acct,
                        "session": session_name,
                        "error": (
                            f"account authentication expired or rejected; run /login "
                            f"({redact_secrets(f'{type(exc).__name__}: {exc}')})"
                        ),
                    }
                raise
            by_ep = {a.endpoint: a for a in assignments}

            sess_obj, token_state = _refresh_session_token(
                store, session_name, by_ep, refresh_margin_min
            )
            if sess_obj is None:
                return 2, {
                    "ok": False,
                    "status": "missing",
                    "reason": token_state,
                    "account": resolved_acct,
                    "session": session_name,
                }

            http_sess = requests.Session() if callable(getattr(requests, "Session", None)) else requests
            if http_sess is not requests and callable(getattr(http_sess, "close", None)):
                stack.callback(http_sess.close)

            tfe_status, tfe_ok = _ping_tfe(
                auth_sess, prod.domain, tun_ep, sess_obj.endpoint, common_headers, timeout
            )
            if tfe_status in ("401", "403"):
                return 4, {
                    "ok": False,
                    "status": "unauthenticated",
                    "reason": "auth_expired_or_denied",
                    "account": resolved_acct,
                    "session": session_name,
                    "token": token_state,
                    "tfe": tfe_status,
                    "tfe_ok": False,
                    "error": f"TFE keep-alive rejected authentication (HTTP {tfe_status}); run /login",
                }
            kernel_status, kernel_ok = _ping_kernel(
                sess_obj, ColabRuntime, http_sess, timeout
            )
            health_status = _probe_health(health_url or "", timeout)

            payload: dict[str, Any] = {
                "ok": tfe_ok,
                "account": resolved_acct,
                "session": session_name,
                "token": token_state,
                "tfe": tfe_status,
                "tfe_ok": tfe_ok,
                "kernel": kernel_status,
                "kernel_ok": kernel_ok,
            }
            if health_url:
                payload["health"] = health_status
            health_degraded = bool(health_url and health_status != "200")
            if (tfe_ok and (not kernel_ok or health_degraded)) or (not tfe_ok and kernel_ok):
                payload["partial"] = True
            if not tfe_ok:
                payload["status"] = "tfe_failed" if kernel_ok else "heartbeat_failed"
                payload["error"] = (
                    f"TFE keep-alive failed ({tfe_status}); kernel={kernel_status}"
                    if kernel_ok
                    else f"TFE ({tfe_status}) and kernel ({kernel_status}) heartbeats failed"
                )

            return (0 if tfe_ok else 1), payload
    except Exception as exc:  # noqa: BLE001
        return 1, {
            "ok": False,
            "status": "error",
            "account": resolved_acct,
            "session": session_name,
            "error": redact_secrets(f"{type(exc).__name__}: {exc}"),
        }


def run_self_test() -> int:
    """Offline unit self-test verifying 3-layer logic without network or colab-cli."""
    import io
    import types

    class _FakeSession:
        def __init__(self, name: str, token: str, url: str, endpoint: str,
                     token_expires_at: Optional[datetime], kernel_id: str = "k1",
                     session_id: str = "s1") -> None:
            self.name = name
            self.token = token
            self.url = url
            self.endpoint = endpoint
            self.token_expires_at = token_expires_at
            self.kernel_id = kernel_id
            self.session_id = session_id

    class _FakeStore:
        def __init__(self, initial: dict[str, _FakeSession]) -> None:
            self._data = initial
            self.saved_count = 0

        @contextlib.contextmanager
        def _lock_exclusive(self):
            yield io.StringIO()

        def _load_raw(self, _f):
            return dict(self._data)

        def _save_raw(self, _f, sessions):
            self._data = dict(sessions)
            self.saved_count += 1

    class _FakeProxyInfo:
        def __init__(self, token: str, url: str, exp: datetime) -> None:
            self.token = token
            self.url = url
            self._exp = exp

        def expires_at(self) -> datetime:
            return self._exp

    class _FakeAssignment:
        def __init__(self, endpoint: str, info: _FakeProxyInfo) -> None:
            self.endpoint = endpoint
            self.runtime_proxy_info = info

    class _KeepaliveTests(unittest.TestCase):
        def test_redact_secrets(self) -> None:
            secret = "Bearer secret_token_123456789012345678901234567890123456"
            out = redact_secrets(secret)
            self.assertNotIn("secret_token_123", out)
            self.assertIn("<redacted>", out)
            jwt = "eyJhbGciOiJub25lIn0.eyJlbWFpbCI6ImFAZXhhbXBsZS5jb20ifQ.c2lnMTIz"
            qurl = f"https://host/api?token=short_tok_99&access_token=ya29.a0AfH6SMBx123456&key=mykey123&jwt={jwt}"
            red_q = redact_secrets(qurl)
            for leak in ("short_tok_99", "ya29.a0AfH6SMBx123456", "mykey123", "eyJhbGciOiJub25lIn0", "c2lnMTIz"):
                self.assertNotIn(leak, red_q)

        def test_should_bypass_proxy_private_and_loopback(self) -> None:
            for h in ("127.0.0.1", "localhost", "::1", "10.0.0.8", "172.16.5.4", "192.168.1.20"):
                self.assertTrue(_should_bypass_proxy(h), h)
            for pub in ("gpu.example.com", "8.8.8.8", "colab.research.google.com"):
                self.assertFalse(_should_bypass_proxy(pub), pub)

        def test_refresh_error_and_tfe_failure_and_health_partial(self) -> None:
            class RefreshError(Exception):
                pass

            now = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
            state_mod = types.ModuleType("colab_cli.state")

            class _HasStore:
                def __init__(self, path=None):
                    self.path = path

                @contextlib.contextmanager
                def _lock_shared(self):
                    yield io.StringIO()

                @contextlib.contextmanager
                def _lock_exclusive(self):
                    yield io.StringIO()

                def _load_raw(self, _f):
                    return {
                        "g4_unbound": _FakeSession(
                            "g4_unbound", "tok", "https://rt", "ep-1", now + timedelta(hours=1)
                        )
                    }

                def _save_raw(self, _f, _s):
                    pass

            state_mod.StateStore = _HasStore  # type: ignore[attr-defined]
            closed_flags: list[str] = []
            auth_sess = mock.MagicMock()
            auth_sess.close.side_effect = lambda: closed_flags.append("auth")
            auth_mod = types.ModuleType("colab_cli.auth")
            auth_mod.AuthProvider = types.SimpleNamespace(OAUTH2="oauth2", ADC="adc")  # type: ignore[attr-defined]
            auth_mod.get_credentials = lambda *a, **k: auth_sess  # type: ignore[attr-defined]

            client_mod = types.ModuleType("colab_cli.client")
            client_mod.TUN_ENDPOINT = "/tun/m"  # type: ignore[attr-defined]
            client_mod.ACCEPT_JSON_HEADER = {"key": "Accept", "value": "application/json"}  # type: ignore[attr-defined]
            client_mod.COLAB_CLIENT_AGENT_HEADER = {"key": "X-Colab-Client-Agent", "value": "colab-cli"}  # type: ignore[attr-defined]
            client_mod.Prod = lambda: types.SimpleNamespace(domain="https://colab.research.google.com")  # type: ignore[attr-defined]
            client_mod.Client = lambda *a, **k: types.SimpleNamespace(
                list_assignments=mock.MagicMock(side_effect=RefreshError("invalid_grant"))
            )  # type: ignore[attr-defined]
            rt_mod = types.ModuleType("colab_cli.runtime")
            rt_mod.ColabRuntime = mock.MagicMock()  # type: ignore[attr-defined]
            req_sess = mock.MagicMock()
            req_sess.close.side_effect = lambda: closed_flags.append("http")
            req_sess.get.return_value = types.SimpleNamespace(
                status_code=200, json=lambda: {"execution_state": "busy"}, close=lambda: None
            )
            req_mod = types.ModuleType("requests")
            req_mod.Session = lambda: req_sess  # type: ignore[attr-defined]
            fake_mods = {
                "requests": req_mod,
                "colab_cli": types.ModuleType("colab_cli"),
                "colab_cli.state": state_mod,
                "colab_cli.auth": auth_mod,
                "colab_cli.client": client_mod,
                "colab_cli.runtime": rt_mod,
            }
            with mock.patch.dict(sys.modules, fake_mods):
                rc_ref, p_ref = run_keepalive_cycle(account="acc1", session_name="g4_unbound")
                self.assertEqual(rc_ref, 4)
                self.assertEqual(p_ref["status"], "unauthenticated")
                self.assertIn("auth", closed_flags)

                # Dead TFE + live kernel must NOT return rc=0 or rc=2 (missing); returns rc=1 with partial=True & tfe_ok=False.
                closed_flags.clear()
                assign_obj = _FakeAssignment(
                    "ep-1", _FakeProxyInfo("tok", "https://rt", now + timedelta(hours=1))
                )
                client_mod.Client = lambda *a, **k: types.SimpleNamespace(
                    list_assignments=lambda: [assign_obj]
                )  # type: ignore[attr-defined]
                auth_sess.get.return_value = types.SimpleNamespace(status_code=502)
                rc_tfe, p_tfe = run_keepalive_cycle(account="acc1", session_name="g4_unbound")
                self.assertEqual(rc_tfe, 1)
                self.assertFalse(p_tfe["ok"])
                self.assertFalse(p_tfe["tfe_ok"])
                self.assertTrue(p_tfe["kernel_ok"])
                self.assertTrue(p_tfe["partial"])
                self.assertEqual(sorted(closed_flags), ["auth", "http"])

                # TFE HTTP 401/403 must classify as rc=4 unauthenticated and close response.
                tfe_closed: list[int] = []
                for auth_code in (401, 403):
                    auth_sess.get.return_value = types.SimpleNamespace(
                        status_code=auth_code,
                        close=lambda c=auth_code: tfe_closed.append(c),
                    )
                    rc_auth, p_auth = run_keepalive_cycle(account="acc1", session_name="g4_unbound")
                    self.assertEqual(rc_auth, 4)
                    self.assertEqual(p_auth["status"], "unauthenticated")
                    self.assertEqual(p_auth["tfe"], str(auth_code))
                self.assertEqual(tfe_closed, [401, 403])

                # Healthy TFE + healthy kernel + non-200 health_url sets partial=True while keeping rc=0.
                auth_sess.get.return_value = types.SimpleNamespace(status_code=200)
                with mock.patch(f"{__name__}._probe_health", return_value="502"):
                    rc_h, p_h = run_keepalive_cycle(
                        account="acc1",
                        session_name="g4_unbound",
                        health_url="http://10.0.0.5:18060/health",
                    )
                self.assertEqual(rc_h, 0)
                self.assertTrue(p_h["ok"])
                self.assertEqual(p_h["health"], "502")
                self.assertTrue(p_h["partial"])

        def test_token_kept_and_refreshed_naive_and_aware(self) -> None:
            now = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
            fresh_exp = now + timedelta(minutes=45)
            store1 = _FakeStore(
                {"g4": _FakeSession("g4", "old", "https://rt", "ep1", fresh_exp)}
            )
            by_ep = {
                "ep1": _FakeAssignment(
                    "ep1", _FakeProxyInfo("new", "https://rt2", now + timedelta(hours=1))
                )
            }
            s1, st1 = _refresh_session_token(store1, "g4", by_ep, 15, now=now)
            self.assertIsNotNone(s1)
            self.assertEqual(st1, "kept")
            self.assertEqual(store1.saved_count, 0)

            # Naive datetime close to expiry triggers refresh and saves.
            naive_near = datetime(2026, 12, 9, 12, 10)
            store2 = _FakeStore(
                {"g4": _FakeSession("g4", "old", "https://rt", "ep1", naive_near)}
            )
            s2, st2 = _refresh_session_token(store2, "g4", by_ep, 15, now=now)
            self.assertEqual(st2, "refreshed")
            self.assertEqual(s2.token, "new")
            self.assertEqual(store2.saved_count, 1)

            # Remote missing returns None + remote_missing.
            s3, st3 = _refresh_session_token(store2, "g4", {}, 15, now=now)
            self.assertIsNone(s3)
            self.assertEqual(st3, "remote_missing")

        def test_tfe_and_kernel_layers_idle_and_busy(self) -> None:
            auth_sess = mock.MagicMock()
            auth_sess.get.return_value = types.SimpleNamespace(status_code=200)
            code, ok = _ping_tfe(
                auth_sess,
                "https://colab.research.google.com/",
                "/tun/m",
                "ep-xyz",
                {"Accept": "application/json"},
                10.0,
            )
            self.assertTrue(ok)
            self.assertEqual(code, "200")
            _, kwargs = auth_sess.get.call_args
            self.assertEqual(kwargs["params"], {"authuser": "0"})
            self.assertEqual(kwargs["headers"]["X-Colab-Tunnel"], "Google")

            sess = _FakeSession("g4", "tok", "https://rt", "ep-xyz", None)
            req_busy = mock.MagicMock()
            req_busy.get.return_value = types.SimpleNamespace(
                status_code=200, json=lambda: {"execution_state": "busy"}
            )
            rt_cls = mock.MagicMock()
            kst, kok = _ping_kernel(sess, rt_cls, req_busy, 5.0)
            self.assertEqual((kst, kok), ("busy_skip", True))
            rt_cls.assert_not_called()

            ws = mock.MagicMock()
            ws.execute.return_value = "msg-42"
            ws.get_shell_msg.return_value = {
                "parent_header": {"msg_id": "msg-42"},
                "content": {"status": "ok"},
            }
            rt_inst = mock.MagicMock()
            rt_inst.kernel_client._manager.client = ws
            rt_cls.return_value = rt_inst
            req_idle = mock.MagicMock()
            req_idle.get.return_value = types.SimpleNamespace(
                status_code=200, json=lambda: {"execution_state": "idle"}
            )
            kst2, kok2 = _ping_kernel(sess, rt_cls, req_idle, 5.0)
            self.assertEqual((kst2, kok2), ("ok", True))
            ws.execute.assert_called_once_with(
                "pass", silent=True, store_history=False, allow_stdin=False
            )
            rt_inst.stop.assert_called_once_with(shutdown_kernel=False)

            # Unready websocket returns ws_not_ready without executing and still stops client.
            ws_unready = mock.MagicMock()
            ws_unready.connection_ready.is_set.return_value = False
            rt_unready = mock.MagicMock()
            rt_unready.kernel_client._manager.client = ws_unready
            rt_cls.return_value = rt_unready
            kst3, kok3 = _ping_kernel(sess, rt_cls, req_idle, 5.0)
            self.assertEqual((kst3, kok3), ("ws_not_ready", False))
            ws_unready.execute.assert_not_called()
            rt_unready.stop.assert_called_once_with(shutdown_kernel=False)

            # Non-200 kernel GET must short-circuit without attempting WS connection and still close response.
            k_closed: list[bool] = []
            req_404 = mock.MagicMock()
            req_404.get.return_value = types.SimpleNamespace(
                status_code=404,
                json=lambda: {},
                close=lambda: k_closed.append(True),
            )
            rt_cls_404 = mock.MagicMock()
            kst4, kok4 = _ping_kernel(sess, rt_cls_404, req_404, 5.0)
            self.assertEqual((kst4, kok4), ("http_404", False))
            rt_cls_404.assert_not_called()
            self.assertEqual(k_closed, [True])

            # _ping_tfe always closes response even on success.
            tfe_resp_closed: list[bool] = []
            auth_sess_c = mock.MagicMock()
            auth_sess_c.get.return_value = types.SimpleNamespace(
                status_code=200, close=lambda: tfe_resp_closed.append(True)
            )
            c_ok, b_ok = _ping_tfe(auth_sess_c, "https://colab.research.google.com", "/tun/m", "ep-1", {}, 5.0)
            self.assertEqual((c_ok, b_ok), ("200", True))
            self.assertEqual(tfe_resp_closed, [True])

        def test_full_cycle_missing_returns_2(self) -> None:
            with tempfile.TemporaryDirectory() as td:
                state_mod = types.ModuleType("colab_cli.state")

                class _Store:
                    def __init__(self, path=None):
                        self.path = path or os.path.join(td, "sessions.json")

                    @contextlib.contextmanager
                    def _lock_shared(self):
                        yield io.StringIO()

                    @contextlib.contextmanager
                    def _lock_exclusive(self):
                        yield io.StringIO()

                    def _load_raw(self, _f):
                        return {
                            "g4_unbound": _FakeSession(
                                "g4_unbound", "tok", "https://rt", "ep-1", None
                            )
                        }

                    def _save_raw(self, _f, _s):
                        pass

                state_mod.StateStore = _Store  # type: ignore[attr-defined]
                auth_mod = types.ModuleType("colab_cli.auth")
                auth_mod.AuthProvider = types.SimpleNamespace(OAUTH2="oauth2", ADC="adc")  # type: ignore[attr-defined]
                auth_mod.get_credentials = lambda *a, **k: mock.MagicMock()  # type: ignore[attr-defined]
                client_mod = types.ModuleType("colab_cli.client")
                client_mod.TUN_ENDPOINT = "/tun/m"  # type: ignore[attr-defined]
                client_mod.ACCEPT_JSON_HEADER = {"key": "Accept", "value": "application/json"}  # type: ignore[attr-defined]
                client_mod.COLAB_CLIENT_AGENT_HEADER = {"key": "X-Colab-Client-Agent", "value": "colab-cli"}  # type: ignore[attr-defined]
                client_mod.Prod = lambda: types.SimpleNamespace(domain="https://colab.research.google.com")  # type: ignore[attr-defined]
                client_mod.Client = lambda *a, **k: types.SimpleNamespace(list_assignments=lambda: [])  # type: ignore[attr-defined]
                rt_mod = types.ModuleType("colab_cli.runtime")
                rt_mod.ColabRuntime = mock.MagicMock()  # type: ignore[attr-defined]
                cli_pkg = types.ModuleType("colab_cli")
                req_mod = types.ModuleType("requests")

                fake_mods = {
                    "requests": req_mod,
                    "colab_cli": cli_pkg,
                    "colab_cli.state": state_mod,
                    "colab_cli.auth": auth_mod,
                    "colab_cli.client": client_mod,
                    "colab_cli.runtime": rt_mod,
                }
                with mock.patch.dict(sys.modules, fake_mods):
                    rc, payload = run_keepalive_cycle(
                        account="acc1", session_name="g4_unbound"
                    )
                    self.assertEqual(rc, 2)
                    self.assertEqual(payload["status"], "missing")

        def test_full_cycle_idle_and_unauthenticated(self) -> None:
            with tempfile.TemporaryDirectory() as td:
                state_mod = types.ModuleType("colab_cli.state")

                class _EmptyStore:
                    def __init__(self, path=None):
                        self.path = path or os.path.join(td, "sessions.json")

                    @contextlib.contextmanager
                    def _lock_shared(self):
                        yield None

                    def _load_raw(self, _f):
                        return {}

                state_mod.StateStore = _EmptyStore  # type: ignore[attr-defined]
                auth_mod = types.ModuleType("colab_cli.auth")
                auth_mod.AuthProvider = types.SimpleNamespace(OAUTH2="oauth2", ADC="adc")  # type: ignore[attr-defined]

                def _raise_eof(*_a, **_k):
                    raise EOFError("EOF when reading a line")

                auth_mod.get_credentials = _raise_eof  # type: ignore[attr-defined]
                client_mod = types.ModuleType("colab_cli.client")
                client_mod.TUN_ENDPOINT = "/tun/m"  # type: ignore[attr-defined]
                client_mod.ACCEPT_JSON_HEADER = {"key": "Accept", "value": "application/json"}  # type: ignore[attr-defined]
                client_mod.COLAB_CLIENT_AGENT_HEADER = {"key": "X-Colab-Client-Agent", "value": "colab-cli"}  # type: ignore[attr-defined]
                rt_mod = types.ModuleType("colab_cli.runtime")
                rt_mod.ColabRuntime = mock.MagicMock()  # type: ignore[attr-defined]
                cli_pkg = types.ModuleType("colab_cli")
                req_mod = types.ModuleType("requests")

                fake_mods = {
                    "requests": req_mod,
                    "colab_cli": cli_pkg,
                    "colab_cli.state": state_mod,
                    "colab_cli.auth": auth_mod,
                    "colab_cli.client": client_mod,
                    "colab_cli.runtime": rt_mod,
                }
                with mock.patch.dict(sys.modules, fake_mods):
                    rc_idle, p_idle = run_keepalive_cycle(
                        account="acc1", session_name="g4_unbound"
                    )
                    self.assertEqual(rc_idle, 3)
                    self.assertEqual(p_idle["status"], "idle_no_session")

                class _HasLocalStore(_EmptyStore):
                    @contextlib.contextmanager
                    def _lock_shared(self):
                        yield io.StringIO()

                    def _load_raw(self, _f):
                        return {
                            "g4_unbound": _FakeSession(
                                "g4_unbound", "tok", "https://rt", "ep-1", None
                            )
                        }

                state_mod.StateStore = _HasLocalStore  # type: ignore[attr-defined]
                with mock.patch.dict(sys.modules, fake_mods):
                    rc_unauth, p_unauth = run_keepalive_cycle(
                        account="acc1", session_name="g4_unbound"
                    )
                    self.assertEqual(rc_unauth, 4)
                    self.assertEqual(p_unauth["status"], "unauthenticated")

        def test_full_cycle_unregistered_account_returns_4(self) -> None:
            class AccountError(Exception):
                pass

            ext_pkg = types.ModuleType("colab_ext")
            ext_acc = types.ModuleType("colab_ext.accounts")
            ext_hooks = types.ModuleType("colab_ext.cli_hooks")
            ext_hooks._patch_auth = lambda: None  # type: ignore[attr-defined]

            def _raise_missing(*_a, **_k):
                raise AccountError(
                    "Account 'acc1' not found (configured: default). Run `colab account add acc1` first."
                )

            ext_acc.resolve_account = _raise_missing  # type: ignore[attr-defined]
            ext_pkg.accounts = ext_acc  # type: ignore[attr-defined]
            ext_pkg.cli_hooks = ext_hooks  # type: ignore[attr-defined]

            cli_pkg = types.ModuleType("colab_cli")
            cli_pkg.cli = types.ModuleType("colab_cli.cli")  # type: ignore[attr-defined]
            fake_mods = {
                "requests": types.ModuleType("requests"),
                "colab_cli": cli_pkg,
                "colab_cli.cli": cli_pkg.cli,
                "colab_cli.state": types.ModuleType("colab_cli.state"),
                "colab_cli.auth": types.ModuleType("colab_cli.auth"),
                "colab_cli.client": types.ModuleType("colab_cli.client"),
                "colab_cli.runtime": types.ModuleType("colab_cli.runtime"),
                "colab_ext": ext_pkg,
                "colab_ext.accounts": ext_acc,
                "colab_ext.cli_hooks": ext_hooks,
            }
            fake_mods["colab_cli.state"].StateStore = mock.MagicMock()  # type: ignore[attr-defined]
            fake_mods["colab_cli.auth"].AuthProvider = types.SimpleNamespace(OAUTH2="oauth2", ADC="adc")  # type: ignore[attr-defined]
            fake_mods["colab_cli.auth"].get_credentials = mock.MagicMock()  # type: ignore[attr-defined]
            fake_mods["colab_cli.runtime"].ColabRuntime = mock.MagicMock()  # type: ignore[attr-defined]

            with mock.patch.dict(sys.modules, fake_mods):
                rc, payload = run_keepalive_cycle(
                    account="acc1", session_name="g4_unbound"
                )
                self.assertEqual(rc, 4)
                self.assertEqual(payload["status"], "unauthenticated")
                self.assertEqual(payload["reason"], "account_not_registered")

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_KeepaliveTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--account", default=os.environ.get("COLAB_ACCOUNT") or None)
    ap.add_argument("--session", default=os.environ.get("COLAB_SESSION", "g4_unbound"))
    ap.add_argument("--health-url", default="")
    ap.add_argument("--refresh-margin-min", type=int, default=15)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--auth", choices=("oauth2", "adc"), default="oauth2")
    ap.add_argument("--oauth-config", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    rc, payload = run_keepalive_cycle(
        account=args.account,
        session_name=args.session,
        health_url=args.health_url or None,
        refresh_margin_min=args.refresh_margin_min,
        timeout=args.timeout,
        auth_mode=args.auth,
        oauth_config=args.oauth_config,
    )
    print(json.dumps(payload, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
