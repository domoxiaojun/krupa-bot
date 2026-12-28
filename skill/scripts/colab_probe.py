#!/usr/bin/env python3
"""Single-process non-interactive Colab account quota & session probe.

Probes `colab-ext` availability, OAuth login state, CCU balance, and active
assignments across multiple accounts inside one Python process without ever
blocking on interactive OAuth prompts.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import contextlib
import contextvars
import importlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

_DEFAULT_HTTP_TIMEOUT_SEC = 15.0
_FUTURE_RESULT_TIMEOUT_SEC = 20.0
_CRED_LOAD_LOCK = threading.Lock()

_BEARER_RE = re.compile(r"(?i)(bearer\s+)[^\s\"']+")
_QUERY_TOKEN_RE = re.compile(
    r"(?i)(\b(?:access_token|id_token|refresh_token|api_key|token|key)=)[^&\s\"'#]+"
)
_TOKEN_RE = re.compile(
    r"(?:eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]*|ya29\.[A-Za-z0-9_.-]{12,}|[A-Za-z0-9_=-]{36,})"
)


def _redact(text: str) -> str:
    if not text:
        return ""
    masked = _BEARER_RE.sub(r"\1<redacted>", str(text))
    masked = _QUERY_TOKEN_RE.sub(r"\1<redacted>", masked)
    return _TOKEN_RE.sub("<redacted>", masked)


def _is_auth_refresh_error(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    seen: set[int] = set()
    cur: BaseException | None = exc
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
            )
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _wrap_session_default_timeout(
    sess: Any, default_timeout: float = _DEFAULT_HTTP_TIMEOUT_SEC
) -> None:
    req_fn = getattr(sess, "request", None)
    if not callable(req_fn) or getattr(sess, "_colab_probe_timeout_wrapped", False):
        return

    def _timed_request(method: Any, url: Any, **kwargs: Any) -> Any:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = default_timeout
        return req_fn(method, url, **kwargs)

    with contextlib.suppress(Exception):
        sess.request = _timed_request
        sess._colab_probe_timeout_wrapped = True


def _make_timed_google_auth_request(
    default_timeout: float = _DEFAULT_HTTP_TIMEOUT_SEC,
) -> tuple[Any, Any]:
    from google.auth.transport.requests import Request as _GoogleAuthRequest

    base_req = _GoogleAuthRequest()
    inner_sess = getattr(base_req, "session", None)
    if inner_sess is not None:
        _wrap_session_default_timeout(inner_sess, default_timeout)

    def _timed_auth_request(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = default_timeout
        return base_req(*args, **kwargs)

    def _close_req() -> None:
        if inner_sess is not None and callable(getattr(inner_sess, "close", None)):
            with contextlib.suppress(Exception):
                inner_sess.close()

    return _timed_auth_request, _close_req


def _decode_jwt_email(id_token: Any) -> str:
    if not isinstance(id_token, str):
        return ""
    parts = id_token.split(".")
    if len(parts) != 3 or not parts[1]:
        return ""
    try:
        padded = parts[1] + ("=" * ((4 - len(parts[1]) % 4) % 4))
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return ""
    email = payload.get("email") if isinstance(payload, dict) else None
    if isinstance(email, str) and "@" in email:
        return email.strip()
    return ""


def _fetch_userinfo_email(access_token: str, timeout: float = 5.0) -> str:
    if not isinstance(access_token, str) or not access_token.strip():
        return ""
    req = urllib.request.Request(
        "https://www.googleapis.com/oauth2/v3/userinfo",
        headers={"Authorization": "Bearer " + access_token.strip()},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            info = json.load(resp)
    except Exception:  # noqa: BLE001
        return ""
    email = info.get("email") if isinstance(info, dict) else None
    if isinstance(email, str) and "@" in email:
        return email.strip()
    return ""


def _persist_account_email(ext_mod: Any, account: str | None, email: str) -> None:
    if ext_mod is not None and account and email and callable(getattr(ext_mod, "update_account_meta", None)):
        with contextlib.suppress(Exception):
            ext_mod.update_account_meta(account, email=email)


def _resolve_email_from_session(
    auth_sess: Any,
    existing_email: str,
    hooks: Any = None,
    ext_mod: Any = None,
    account: str | None = None,
) -> str:
    if existing_email:
        return existing_email
    creds = getattr(auth_sess, "credentials", None)
    if creds is None:
        return ""
    email = _decode_jwt_email(getattr(creds, "id_token", None))
    if email:
        _persist_account_email(ext_mod, account, email)
        return email
    token = getattr(creds, "token", None)
    if isinstance(token, str) and token.strip():
        if hooks is not None and account and callable(getattr(hooks, "record_authorized_identity", None)):
            with contextlib.suppress(Exception):
                info = hooks.record_authorized_identity(account, token)
                if isinstance(info, dict):
                    raw_email = info.get("email")
                    if isinstance(raw_email, str) and "@" in raw_email:
                        return raw_email.strip()
        email = _fetch_userinfo_email(token)
        if email:
            _persist_account_email(ext_mod, account, email)
            return email
    return ""


def _probe_via_sdk(
    session_name: str,
    sessions_file: str | None,
    oauth_cfg: str,
    existing_email: str = "",
    hooks: Any = None,
    ext_mod: Any = None,
    account: str | None = None,
    auth_provider: str = "oauth2",
) -> dict[str, Any]:
    from colab_cli import client as colab_client
    from colab_cli.auth import AuthProvider, get_credentials
    from colab_cli.state import StateStore

    store = StateStore(sessions_file) if sessions_file else StateStore()
    ep_to_name: dict[str, str] = {}
    with contextlib.suppress(Exception):
        ep_to_name = {sess.endpoint: name for name, sess in store.list().items() if sess.endpoint}

    provider = AuthProvider.ADC if (auth_provider or "").lower() == "adc" and hasattr(AuthProvider, "ADC") else AuthProvider.OAUTH2
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    try:
        with _CRED_LOAD_LOCK:
            with open(os.devnull, "r", encoding="utf-8") as devnull, contextlib.redirect_stdout(
                buf_out
            ), contextlib.redirect_stderr(buf_err):
                old_stdin = sys.stdin
                sys.stdin = devnull
                try:
                    auth_sess = get_credentials(oauth_cfg, provider=provider)
                finally:
                    sys.stdin = old_stdin
    except (EOFError, SystemExit) as exc:
        return {
            "auth_state": "unauthenticated",
            "auth_note": "未登录",
            "usage_raw": _redact(f"{buf_out.getvalue()}\n{buf_err.getvalue()}\n{exc}".strip()),
            "sessions_raw": "unauthenticated",
        }
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}".lower()
        if any(
            k in msg
            for k in (
                "eof",
                "authorize",
                "not authenticated",
                "credentials",
                "aborted",
                "no client",
                "account not found",
            )
        ):
            return {
                "auth_state": "unauthenticated",
                "auth_note": "未登录",
                "usage_raw": _redact(f"{type(exc).__name__}: {exc}"),
                "sessions_raw": "unauthenticated",
            }
        return {
            "auth_state": "error",
            "auth_note": _redact(str(exc))[:36],
            "usage_raw": _redact(f"{type(exc).__name__}: {exc}"),
            "sessions_raw": "",
        }

    try:
        _wrap_session_default_timeout(auth_sess, _DEFAULT_HTTP_TIMEOUT_SEC)

        # Ensure credentials are refreshed once before concurrent API calls so
        # requests.AuthorizedSession does not race on token refresh.
        creds = getattr(auth_sess, "credentials", None)
        if creds is not None and not getattr(creds, "valid", True) and callable(getattr(creds, "refresh", None)):
            try:
                timed_req, close_req = _make_timed_google_auth_request(_DEFAULT_HTTP_TIMEOUT_SEC)
            except Exception:  # noqa: BLE001
                timed_req, close_req = None, lambda: None
            try:
                if timed_req is not None:
                    creds.refresh(timed_req)
                else:
                    creds.refresh(None)
            except Exception as exc:  # noqa: BLE001
                if _is_auth_refresh_error(exc):
                    return {
                        "auth_state": "unauthenticated",
                        "auth_note": "未登录",
                        "usage_raw": _redact(f"{type(exc).__name__}: {exc}"),
                        "sessions_raw": "unauthenticated",
                    }
                return {
                    "auth_state": "error",
                    "auth_note": _redact(str(exc))[:36],
                    "usage_raw": _redact(f"{type(exc).__name__}: {exc}"),
                    "sessions_raw": "",
                }
            finally:
                close_req()

        client = colab_client.Client(colab_client.Prod(), auth_sess)
        result: dict[str, Any] = {
            "auth_state": "ok",
            "auth_note": "",
            "sessions": sorted(ep_to_name.values()),
        }

        def _call_ccu():
            return client.get_consumption_user_info()

        def _call_assignments():
            return client.list_assignments()

        ccu_val = None
        ccu_err: Exception | None = None
        assign_val = None
        assign_err: Exception | None = None
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        try:
            ctx_ccu = contextvars.copy_context()
            ctx_assign = contextvars.copy_context()
            fut_ccu = pool.submit(ctx_ccu.run, _call_ccu)
            fut_assign = pool.submit(ctx_assign.run, _call_assignments)
            try:
                ccu_val = fut_ccu.result(timeout=_FUTURE_RESULT_TIMEOUT_SEC)
            except Exception as exc:  # noqa: BLE001
                ccu_err = exc
            try:
                assign_val = fut_assign.result(timeout=_FUTURE_RESULT_TIMEOUT_SEC)
            except Exception as exc:  # noqa: BLE001
                assign_err = exc
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if (
            ccu_val is None
            and assign_val is None
            and (_is_auth_refresh_error(ccu_err) or _is_auth_refresh_error(assign_err))
        ):
            err_obj = ccu_err if _is_auth_refresh_error(ccu_err) else assign_err
            return {
                "auth_state": "unauthenticated",
                "auth_note": "未登录",
                "usage_raw": _redact(f"{type(err_obj).__name__}: {err_obj}"),
                "sessions_raw": "unauthenticated",
            }

        if ccu_err is None and ccu_val is not None:
            result.update(
                balance=ccu_val.paid_compute_units_balance,
                has_balance=True,
                rate_per_hr=ccu_val.consumption_rate_hourly,
                has_rate=True,
                usage_raw=(
                    f"Available compute units: {ccu_val.paid_compute_units_balance:.2f}\n"
                    f"Consumption rate: {ccu_val.consumption_rate_hourly:.2f}/hr\n"
                    f"Active assignments: {ccu_val.assignments_count}"
                ),
            )
        else:
            result.update(auth_state="error", auth_note="余额查询失败", usage_raw=_redact(str(ccu_err)))

        if assign_err is None and assign_val is not None:
            lines: list[str] = []
            sess_labels: list[str] = []
            active_g4 = False
            any_active_g4 = False
            has_orphan_g4 = False
            active_hw = ""
            for a in assign_val:
                ep = getattr(a, "endpoint", "")
                raw_acc = getattr(a, "accelerator", "")
                accel = getattr(raw_acc, "value", str(raw_acc))
                sname = ep_to_name.get(ep, "?")
                line = f"[{sname}] {ep} | Hardware: {accel}"
                lines.append(line)
                sess_tag = sname if sname != "?" else (ep or "remote")
                sess_labels.append(f"{sess_tag} ({accel or 'unknown'})")
                if accel.upper() == "G4":
                    any_active_g4 = True
                    if not active_g4:
                        active_hw = f"Hardware: {accel}"
                    if sname == "?":
                        has_orphan_g4 = True
                    elif sname == session_name:
                        active_g4 = True
                        active_hw = f"Hardware: {accel}"
                elif not active_hw:
                    active_hw = f"Hardware: {accel}"
            sess_raw = "\n".join(lines) if lines else "No active sessions"
            result.update(
                active_g4=active_g4,
                any_active_g4=any_active_g4,
                has_orphan_g4=has_orphan_g4,
                active_hw=active_hw,
                sessions_raw=sess_raw,
                sessions=sess_labels,
            )
        else:
            note = "会话查询失败" if result["auth_state"] == "ok" else "余额和会话查询失败"
            result.update(auth_state="error", auth_note=note, sessions_raw=_redact(str(assign_err)))

        if not existing_email:
            detected_email = _resolve_email_from_session(
                auth_sess, existing_email, hooks=hooks, ext_mod=ext_mod, account=account
            )
            if detected_email:
                result["email"] = detected_email
        return result
    finally:
        if callable(getattr(auth_sess, "close", None)):
            with contextlib.suppress(Exception):
                auth_sess.close()


def probe_accounts(
    accounts_list: list[str],
    session_name: str,
    oauth_config: str | None = None,
    default_account: str | None = None,
) -> dict[str, Any]:
    with contextlib.suppress(Exception):
        import colab_cli.cli  # noqa: F401

    hooks = None
    ext_mod = None
    with contextlib.suppress(ImportError):
        hooks = importlib.import_module("colab_ext.cli_hooks")
        ext_mod = importlib.import_module("colab_ext.accounts")
        with contextlib.suppress(Exception):
            hooks._patch_auth()

    default_oauth = oauth_config or os.path.expanduser("~/.colab-cli-oauth-config.json")
    results: list[dict[str, Any]] = []

    if ext_mod is None:
        owner = default_account if default_account in accounts_list else next(iter(accounts_list), None)
        first_res = _probe_via_sdk(session_name, None, default_oauth)
        for acc in accounts_list:
            if acc == owner:
                results.append(
                    {
                        "account": acc,
                        "email": "",
                        "registered": True,
                        "auth_provider": "oauth2",
                        "auth_storage": "default",
                        "drive_label": "",
                        "sessions": [],
                        **first_res,
                    }
                )
            else:
                results.append(
                    {
                        "account": acc,
                        "email": "",
                        "registered": False,
                        "auth_provider": "oauth2",
                        "auth_storage": "",
                        "drive_label": "",
                        "sessions": [],
                        "auth_state": "no_colab_ext",
                        "auth_note": "需安装 colab-ext",
                        "balance": 0.0,
                        "has_balance": False,
                        "rate_per_hr": 0.0,
                        "has_rate": False,
                        "active_g4": False,
                        "active_hw": "",
                        "usage_raw": "(缺少 colab-ext，无法查询独立账号)",
                        "sessions_raw": "",
                    }
                )
        return {"has_ext": False, "accounts": results}

    reg_accounts: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        reg = ext_mod.load_registry()
        if isinstance(reg, dict) and isinstance(reg.get("accounts"), dict):
            reg_accounts = reg["accounts"]

    def _probe_one_account(acc: str) -> dict[str, Any]:
        meta = reg_accounts.get(acc) if isinstance(reg_accounts, dict) else None
        registered = isinstance(meta, dict)
        email = str(meta.get("email") or "") if registered else ""
        auth_provider = str(meta.get("auth_provider") or "oauth2").lower() if registered else "oauth2"
        auth_storage = ""
        drive_label = ""
        with contextlib.suppress(Exception):
            auth_info = ext_mod.inspect_colab_auth_nonblocking(acc)
            if isinstance(auth_info, dict):
                auth_storage = str(auth_info.get("storage") or "")
        with contextlib.suppress(Exception):
            drv_acct, drv_src = ext_mod.resolve_drive_account(acc, for_consent=False)
            ready = os.path.exists(ext_mod.dfs_store_path(drv_acct))
            if drv_acct == acc:
                drive_label = "已就绪" if ready else "未配置"
            elif str(drv_src).startswith("bound:"):
                drive_label = f"->{drv_acct} ({'已就绪' if ready else '未配置'})"
            else:
                drive_label = f"默认:{drv_acct} ({'已就绪' if ready else '未配置'})"

        entry: dict[str, Any] = {
            "account": acc,
            "email": email,
            "registered": registered,
            "auth_provider": auth_provider,
            "auth_storage": auth_storage,
            "drive_label": drive_label,
            "sessions": [],
            "auth_state": "unauthenticated",
            "auth_note": "未登录",
            "balance": 0.0,
            "has_balance": False,
            "rate_per_hr": 0.0,
            "has_rate": False,
            "active_g4": False,
            "active_hw": "",
            "usage_raw": "",
            "sessions_raw": "",
        }
        try:
            resolved, _ = ext_mod.resolve_account(explicit=acc)
            with ext_mod.account_context(resolved, source="probe", non_interactive=True):
                s_path = ext_mod.sessions_path(resolved)
                acct_oauth = ext_mod.oauth_config_path(resolved)
                use_oauth = acct_oauth if os.path.exists(acct_oauth) else default_oauth
                probed = _probe_via_sdk(
                    session_name,
                    s_path,
                    use_oauth,
                    existing_email=email,
                    hooks=hooks,
                    ext_mod=ext_mod,
                    account=resolved,
                    auth_provider=auth_provider,
                )
                entry.update(probed)
        except (SystemExit, KeyError, ValueError, FileNotFoundError) as exc:
            entry["auth_state"] = "unauthenticated"
            entry["auth_note"] = "未登录"
            entry["usage_raw"] = _redact(str(exc))
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if "not found" in msg or "unauth" in msg or "eof" in msg:
                entry["auth_state"] = "unauthenticated"
                entry["auth_note"] = "未登录"
            else:
                entry["auth_state"] = "error"
                entry["auth_note"] = _redact(str(exc))[:36]
            entry["usage_raw"] = _redact(f"{type(exc).__name__}: {exc}")
        return entry

    if len(accounts_list) <= 1:
        results = [_probe_one_account(acc) for acc in accounts_list]
    else:
        max_workers = min(4, len(accounts_list))
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        try:
            futs = [pool.submit(_probe_one_account, acc) for acc in accounts_list]
            for acc, fut in zip(accounts_list, futs, strict=True):
                try:
                    results.append(fut.result(timeout=_FUTURE_RESULT_TIMEOUT_SEC + 5.0))
                except Exception as exc:  # noqa: BLE001
                    results.append(
                        {
                            "account": acc,
                            "email": "",
                            "registered": False,
                            "auth_provider": "oauth2",
                            "auth_storage": "",
                            "drive_label": "",
                            "sessions": [],
                            "auth_state": "error",
                            "auth_note": "查询超时",
                            "balance": 0.0,
                            "has_balance": False,
                            "rate_per_hr": 0.0,
                            "has_rate": False,
                            "active_g4": False,
                            "active_hw": "",
                            "usage_raw": _redact(f"{type(exc).__name__}: {exc}"),
                            "sessions_raw": "",
                        }
                    )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    return {"has_ext": True, "accounts": results}


def run_self_test() -> int:
    import types

    class _KeepTests(unittest.TestCase):
        def test_no_ext_unauthenticated_and_with_ext_ok(self) -> None:
            with tempfile.TemporaryDirectory() as td:
                cli_pkg = types.ModuleType("colab_cli")
                cli_cli = types.ModuleType("colab_cli.cli")


                class _FakeSess:
                    def __init__(self, ep: str) -> None:
                        self.endpoint = ep

                class _FakeStore:
                    def __init__(self, path: str | None = None) -> None:
                        self.path = path or os.path.join(td, "sessions.json")

                    def list(self) -> dict[str, _FakeSess]:
                        return {"g4_unbound": _FakeSess("ep-g4-1")}

                def _raise_eof(*_a, **_k):
                    raise EOFError("EOF when reading a line")

                auth_mod = types.SimpleNamespace(
                    AuthProvider=types.SimpleNamespace(OAUTH2="oauth2"), get_credentials=_raise_eof,
                )
                client_mod = types.SimpleNamespace()

                fake_mods = {
                    "colab_cli": cli_pkg,
                    "colab_cli.cli": cli_cli,
                    "colab_cli.state": types.SimpleNamespace(StateStore=_FakeStore),
                    "colab_cli.auth": auth_mod,
                    "colab_cli.client": client_mod,
                    "colab_ext": None,
                }
                with mock.patch.dict(sys.modules, fake_mods):
                    res = probe_accounts(["acc1", "acc2"], "g4_unbound")
                    self.assertFalse(res["has_ext"])
                    self.assertEqual(res["accounts"][0]["auth_state"], "unauthenticated")
                    self.assertEqual(res["accounts"][1]["auth_state"], "no_colab_ext")
                    reversed_owner = probe_accounts(["acc1", "acc2"], "g4_unbound", default_account="acc2")
                    self.assertEqual(reversed_owner["accounts"][0]["auth_state"], "no_colab_ext")
                    self.assertEqual(reversed_owner["accounts"][1]["auth_state"], "unauthenticated")

                # Test with colab_ext + authenticated acc1 + unauth acc2
                auth_mod.get_credentials = lambda cfg, **_k: (
                    (_ for _ in ()).throw(EOFError("eof"))
                    if "acc2" in str(cfg)
                    else mock.MagicMock()
                )
                client_mod.Prod = lambda: types.SimpleNamespace()
                client_mod.Client = lambda *_a, **_k: types.SimpleNamespace(
                    get_consumption_user_info=lambda: types.SimpleNamespace(
                        paid_compute_units_balance=1234.5,
                        consumption_rate_hourly=12.25,
                        assignments_count=1,
                    ),
                    list_assignments=lambda: [
                        types.SimpleNamespace(
                            endpoint="ep-g4-1",
                            accelerator=types.SimpleNamespace(value="G4"),
                        )
                    ],
                )
                ext_pkg = types.ModuleType("colab_ext")
                ext_accts = types.SimpleNamespace()
                ext_hooks = types.SimpleNamespace()
                ext_hooks._patch_auth = lambda: None
                ext_accts.resolve_account = lambda explicit=None: (explicit or "acc1", {})
                ext_accts.load_registry = lambda: {
                    "active": "acc1",
                    "accounts": {
                        "acc1": {"email": "alice@example.com", "auth_provider": "oauth2"},
                    },
                }
                ext_accts.inspect_colab_auth_nonblocking = lambda a: {"storage": "file"} if a == "acc1" else {}
                ext_accts.resolve_drive_account = lambda a, for_consent=False: (a, "own")
                ext_accts.dfs_store_path = lambda a: os.path.join(td, f"dfs_{a}.json")

                @contextlib.contextmanager
                def _ctx(_acct, **_k):
                    yield

                ext_accts.account_context = _ctx
                ext_accts.sessions_path = lambda _a: os.path.join(td, "sessions.json")

                def _oauth_path(a: str) -> str:
                    p = os.path.join(td, f"{a}.json")
                    Path(p).write_text("{}", encoding="utf-8")
                    return p

                ext_accts.oauth_config_path = _oauth_path
                fake_ext = {
                    **fake_mods,
                    "colab_ext": ext_pkg,
                    "colab_ext.accounts": ext_accts,
                    "colab_ext.cli_hooks": ext_hooks,
                }
                with mock.patch.dict(sys.modules, fake_ext):
                    res2 = probe_accounts(["acc1", "acc2"], "g4_unbound")
                    self.assertTrue(res2["has_ext"])
                    self.assertEqual(res2["accounts"][0]["auth_state"], "ok")
                    self.assertEqual(res2["accounts"][0]["email"], "alice@example.com")
                    self.assertTrue(res2["accounts"][0]["registered"])
                    self.assertEqual(res2["accounts"][0]["sessions"], ["g4_unbound (G4)"])
                    self.assertTrue(res2["accounts"][0]["active_g4"])
                    self.assertAlmostEqual(res2["accounts"][0]["balance"], 1234.5)
                    self.assertEqual(res2["accounts"][1]["auth_state"], "unauthenticated")
                    self.assertFalse(res2["accounts"][1]["registered"])

                    broken = mock.MagicMock()
                    broken.get_consumption_user_info.return_value = types.SimpleNamespace(
                        paid_compute_units_balance=42.0, consumption_rate_hourly=0.0, assignments_count=0,
                    )
                    broken.list_assignments.side_effect = TimeoutError("fixture")
                    with mock.patch.object(client_mod, "Client", return_value=broken):
                        account = probe_accounts(["acc1"], "g4_unbound")["accounts"][0]
                    self.assertEqual(account["auth_state"], "error")
                    self.assertEqual(account["balance"], 42.0)
                    broken.get_consumption_user_info.side_effect = TimeoutError("quota")
                    broken.list_assignments.side_effect = None
                    broken.list_assignments.return_value = [types.SimpleNamespace(endpoint="ep-g4-1", accelerator="G4")]
                    with mock.patch.object(client_mod, "Client", return_value=broken):
                        partial = probe_accounts(["acc1"], "g4_unbound")["accounts"][0]
                    self.assertTrue(partial["active_g4"])
                    self.assertFalse(partial["has_balance"])

                    # Test automatic email backfill behavior:
                    # 1) Existing email in accounts.json should not call record_authorized_identity.
                    recorded_calls: list[tuple[str, str]] = []
                    updated_meta: list[tuple[str, dict[str, Any]]] = []
                    ext_hooks.record_authorized_identity = lambda a, t: (
                        recorded_calls.append((a, t)) or {"email": f"{a}@backfilled.gmail.com"}
                    )
                    ext_accts.update_account_meta = lambda a, **kw: updated_meta.append((a, kw))

                    probe_accounts(["acc1"], "g4_unbound")
                    self.assertEqual(recorded_calls, [])

                    # 2) Empty email with valid access token triggers record_authorized_identity.
                    ext_accts.load_registry = lambda: {
                        "active": "acc1",
                        "accounts": {
                            "acc1": {"email": "", "auth_provider": "oauth2"},
                            "acc3": {"email": "", "auth_provider": "oauth2"},
                        },
                    }
                    b64_payload = base64.urlsafe_b64encode(
                        json.dumps({"email": "jwtuser@gmail.com"}).encode("utf-8")
                    ).decode("ascii").rstrip("=")
                    fake_jwt = f"eyJhbGciOiJub25lIn0.{b64_payload}.sig"
                    auth_mod.get_credentials = lambda cfg, **_k: (
                        types.SimpleNamespace(credentials=types.SimpleNamespace(token="", id_token=fake_jwt))
                        if "acc3" in str(cfg)
                        else types.SimpleNamespace(credentials=types.SimpleNamespace(token="tok-acc1-secret", id_token=None))
                    )

                    backfilled = probe_accounts(["acc1", "acc3"], "g4_unbound")["accounts"]
                    self.assertEqual(recorded_calls, [("acc1", "tok-acc1-secret")])
                    self.assertEqual(backfilled[0]["email"], "acc1@backfilled.gmail.com")
                    self.assertNotIn("tok-acc1-secret", json.dumps(backfilled))

                    # 3) Empty email with JWT id_token decodes locally and persists via update_account_meta.
                    self.assertEqual(backfilled[1]["email"], "jwtuser@gmail.com")
                    self.assertEqual(updated_meta, [("acc3", {"email": "jwtuser@gmail.com"})])

                    # 4) RefreshError on invalid creds immediately returns unauthenticated and closes session.
                    class RefreshError(Exception):
                        pass

                    closed_sessions: list[bool] = []
                    expired_creds = types.SimpleNamespace(
                        valid=False,
                        refresh=mock.MagicMock(side_effect=RefreshError("invalid_grant: token revoked")),
                    )
                    expired_sess = types.SimpleNamespace(
                        credentials=expired_creds,
                        close=lambda: closed_sessions.append(True),
                    )
                    auth_mod.get_credentials = lambda *_a, **_k: expired_sess
                    client_spy = mock.MagicMock()
                    with mock.patch.object(client_mod, "Client", client_spy):
                        unauth_acc = probe_accounts(["acc1"], "g4_unbound")["accounts"][0]
                    self.assertEqual(unauth_acc["auth_state"], "unauthenticated")
                    client_spy.assert_not_called()
                    self.assertEqual(closed_sessions, [True])

                    # 5) Multiple assignments prefer any G4 in active_hw even when non-G4 comes first.
                    multi_sess = types.SimpleNamespace(
                        credentials=types.SimpleNamespace(valid=True, token="", id_token=None),
                        request=lambda method, url, **kw: kw,
                        close=lambda: closed_sessions.append(True),
                    )
                    auth_mod.get_credentials = lambda *_a, **_k: multi_sess
                    multi_client = mock.MagicMock()
                    multi_client.get_consumption_user_info.return_value = types.SimpleNamespace(
                        paid_compute_units_balance=99.0,
                        consumption_rate_hourly=12.0,
                        assignments_count=2,
                    )
                    multi_client.list_assignments.return_value = [
                        types.SimpleNamespace(endpoint="ep-cpu", accelerator="CPU"),
                        types.SimpleNamespace(endpoint="ep-orphan-g4", accelerator="G4"),
                    ]
                    with mock.patch.object(client_mod, "Client", return_value=multi_client):
                        multi_acc = probe_accounts(["acc1"], "g4_unbound")["accounts"][0]
                    self.assertTrue(multi_acc["any_active_g4"])
                    self.assertTrue(multi_acc["has_orphan_g4"])
                    self.assertFalse(multi_acc["active_g4"])
                    self.assertEqual(multi_acc["active_hw"], "Hardware: G4")
                    self.assertEqual(multi_sess.request("GET", "https://example.com")["timeout"], _DEFAULT_HTTP_TIMEOUT_SEC)

                    # 6) Secret redaction covers Bearer, JWT, and URL query tokens.
                    red = _redact(
                        "Bearer short_tok https://x?token=tok1&key=k2&access_token=ya29.a0AfH6SMBx123 "
                        "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0.c2ln"
                    )
                    for leak in ("short_tok", "tok1", "k2", "ya29.a0AfH6SMBx123", "eyJhbGciOiJub25lIn0"):
                        self.assertNotIn(leak, red)

                    # 7) Concurrent multi-account probe preserves ContextVar isolation & ordering.
                    import contextvars
                    import time as _time
                    active_var: contextvars.ContextVar[str] = contextvars.ContextVar("test_acct", default="")

                    @contextlib.contextmanager
                    def _iso_ctx(acct, **_k):
                        tok = active_var.set(acct)
                        try:
                            yield
                        finally:
                            active_var.reset(tok)

                    ext_accts.account_context = _iso_ctx
                    ext_accts.load_registry = lambda: {
                        "active": "acc1",
                        "accounts": {
                            "acc1": {"email": "a1@example.com", "auth_provider": "oauth2"},
                            "acc2": {"email": "a2@example.com", "auth_provider": "oauth2"},
                            "acc3": {"email": "a3@example.com", "auth_provider": "oauth2"},
                        },
                    }
                    auth_mod.get_credentials = lambda cfg, **_k: types.SimpleNamespace(
                        _acct=active_var.get(),
                        credentials=types.SimpleNamespace(valid=True, token="", id_token=None),
                    )

                    def _iso_client(_env, sess):
                        owner = sess._acct
                        def _ccu():
                            _time.sleep(0.02)
                            self.assertEqual(active_var.get(), owner)
                            bal = {"acc1": 101.0, "acc2": 202.0, "acc3": 303.0}[owner]
                            return types.SimpleNamespace(
                                paid_compute_units_balance=bal,
                                consumption_rate_hourly=0.0,
                                assignments_count=0,
                            )
                        return types.SimpleNamespace(
                            get_consumption_user_info=_ccu,
                            list_assignments=lambda: [],
                        )

                    with mock.patch.object(client_mod, "Client", _iso_client):
                        iso = probe_accounts(["acc1", "acc2", "acc3"], "g4_unbound")["accounts"]
                    self.assertEqual([a["account"] for a in iso], ["acc1", "acc2", "acc3"])
                    self.assertEqual([a["balance"] for a in iso], [101.0, 202.0, 303.0])

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_KeepTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--accounts", default="acc1,acc2")
    ap.add_argument("--session", default="g4_unbound")
    ap.add_argument("--default-account", default=None)
    ap.add_argument("--oauth-config", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    accts = [a.strip() for a in args.accounts.replace(" ", ",").split(",") if a.strip()]
    if not accts:
        accts = ["acc1", "acc2"]
    with contextlib.redirect_stdout(sys.stderr):
        payload = probe_accounts(accts, args.session, args.oauth_config, args.default_account)
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
