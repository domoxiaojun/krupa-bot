#!/usr/bin/env python3
"""Adopt a browser-created Colab assignment into the local CLI session store.

When G4 capacity blocks `colab new` (HTTP 503) users often allocate the runtime
from the Colab web UI instead. That assignment shows up in `colab sessions` as
an orphan `[?] <endpoint>` line because it has no local session record, and the
bot's managed cleanup used to stop it as an orphan. This helper writes the
server-side assignment (runtime proxy token/url + endpoint) into the account's
local sessions.json under the requested session name so `colab exec` / upload /
deploy can reuse the manually grabbed G4 immediately.

Run it with the colab CLI interpreter (`google-colab-cli` tool venv), e.g.:

    /root/.local/share/uv/tools/google-colab-cli/bin/python colab_adopt.py \
        --account acc1 --session g4_unbound

Exit codes: 0 = adopted (or dry-run found candidate), 1 = no candidate,
2 = error (auth/state/invalid request).
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import sys
import tempfile
from collections.abc import Iterator
from typing import Any, Optional

_ACCOUNT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$")


def _config_dir() -> str:
    base = os.environ.get("COLAB_CLI_CONFIG_DIR") or "~/.config/colab-cli"
    return os.path.abspath(os.path.expanduser(base))


def _validate_account(name: str) -> str:
    if not name or ".." in name or not _ACCOUNT_RE.fullmatch(name):
        raise ValueError(f"invalid account name: {name!r}")
    return name


def _account_dir(account: str) -> str:
    return os.path.join(_config_dir(), "accounts", _validate_account(account))


def _sessions_path(account: str) -> str:
    return os.path.join(_account_dir(account), "sessions.json")


def _oauth_token_path(account: str) -> str:
    return os.path.join(_account_dir(account), "oauth_token.json")


def _atomic_write_private(path: str, text: str) -> None:
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if os.path.exists(tmp):
                os.unlink(tmp)


def _load_credentials(account: str) -> Any:
    token_path = _oauth_token_path(account)
    if not os.path.isfile(token_path):
        raise RuntimeError(f"account oauth token missing at {token_path}")
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    with open(token_path, "r", encoding="utf-8") as fh:
        creds = Credentials.from_authorized_user_info(json.load(fh))
    if not creds.valid and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        _atomic_write_private(token_path, creds.to_json())
    return creds


def _load_sessions(path: str) -> dict[str, dict[str, Any]]:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@contextlib.contextmanager
def _sessions_lock(sessions_file: str) -> Iterator[None]:
    """Acquire an exclusive flock on a sidecar `.lock` file so atomic os.replace() never breaks locking."""
    parent = os.path.dirname(sessions_file) or "."
    os.makedirs(parent, exist_ok=True)
    lock_path = f"{sessions_file}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    with contextlib.suppress(OSError):
        os.chmod(lock_path, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _save_sessions(path: str, data: dict[str, dict[str, Any]]) -> None:
    _atomic_write_private(path, json.dumps(data, indent=2) + "\n")


def _norm_ep(ep: str) -> str:
    return (ep or "").strip().rstrip("/")


def _accelerator_value(assignment: Any) -> str:
    accel = getattr(assignment, "accelerator", None)
    if accel is None:
        return ""
    val = getattr(accel, "value", accel)
    return str(val) if val is not None else ""


def adopt(*, account: str, session: str, endpoint: Optional[str], dry_run: bool) -> tuple[int, str]:
    if not session or not session.strip():
        return 2, "empty session name"
    account = _validate_account(account)
    from colab_cli.client import Client, Prod
    from google.auth.transport.requests import AuthorizedSession

    creds = _load_credentials(account)
    client = Client(Prod(), AuthorizedSession(creds))
    assignments = client.list_assignments()
    live_endpoints = {_norm_ep(str(a.endpoint)) for a in assignments}
    sessions_file = _sessions_path(account)
    wants_endpoint = _norm_ep(endpoint or "")

    def _select_and_maybe_write() -> tuple[int, str]:
        local = _load_sessions(sessions_file)
        # Prune stale local records (their assignment is gone server-side).
        local = {
            name: rec
            for name, rec in local.items()
            if isinstance(rec, dict) and _norm_ep(str(rec.get("endpoint") or "")) in live_endpoints
        }
        tracked_endpoints = {_norm_ep(str(rec.get("endpoint") or "")) for rec in local.values()}

        target = None
        for a in assignments:
            if _accelerator_value(a) != "G4":
                continue
            ep = _norm_ep(str(a.endpoint))
            if wants_endpoint and ep != wants_endpoint:
                continue
            if ep in tracked_endpoints:
                # Already tracked by a local session record; only accept if it is
                # the same name we're asked to adopt.
                local_name = next(
                    (n for n, rec in local.items() if _norm_ep(str(rec.get("endpoint") or "")) == ep),
                    None,
                )
                if local_name == session:
                    return 0, f"already adopted: {session} -> {ep}"
                continue
            if session in local:
                # Session name is used by a different live assignment.
                continue
            target = a
            break

        if target is None:
            return 1, "no untracked G4 assignment to adopt"

        ep = str(target.endpoint)
        info = target.runtime_proxy_info
        variant_obj = getattr(target, "variant", None)
        shape_obj = getattr(target, "machine_shape", None)
        record = {
            "name": session,
            "token": info.token,
            "url": info.url,
            "endpoint": ep,
            "token_expires_at": info.expires_at().isoformat(),
            "variant": getattr(variant_obj, "name", str(variant_obj)) if variant_obj is not None else "",
            "accelerator": _accelerator_value(target),
            "machine_shape": getattr(shape_obj, "name", str(shape_obj)) if shape_obj is not None else "",
            "kernel_id": None,
            "session_id": None,
            "last_execution": None,
            "running": None,
        }
        if dry_run:
            return 0, f"would adopt G4 endpoint {ep} as {session}"
        local[session] = record
        _save_sessions(sessions_file, local)
        return 0, f"adopted G4 endpoint {ep} as {session}"

    if dry_run:
        return _select_and_maybe_write()
    with _sessions_lock(sessions_file):
        return _select_and_maybe_write()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--account", required=True, help="Colab account profile name")
    ap.add_argument("--session", required=True, help="Local session name to save under")
    ap.add_argument("--endpoint", default="", help="Specific orphan endpoint to adopt")
    ap.add_argument("--dry-run", action="store_true", help="Do not modify sessions.json")
    args = ap.parse_args(argv)
    try:
        rc, msg = adopt(
            account=args.account,
            session=args.session,
            endpoint=args.endpoint or None,
            dry_run=args.dry_run,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[colab-adopt] ERROR: {exc}", file=sys.stderr)
        return 2
    if msg:
        print(f"[colab-adopt] {msg}", file=sys.stderr if rc else sys.stdout)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
