#!/usr/bin/env python3
"""Offline unit tests for skill/scripts/colab_adopt.py (EVAL-02 orphan adoption guard).

Specifically guards against commit b4e36d4 (importing AuthorizedSession from
google.auth.transport.requests rather than requests), atomic 0600 sessions.json
writes, stale-session pruning, dry-run safety, and non-G4 / foreign-session isolation.
"""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import stat
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "skill" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_adopt  # noqa: E402


class _FakeEnum:
    def __init__(self, name: str, value: str | None = None) -> None:
        self.name = name
        self.value = value if value is not None else name


class _FakeProxyInfo:
    def __init__(self, token: str, url: str) -> None:
        self.token = token
        self.url = url

    def expires_at(self) -> dt.datetime:
        return dt.datetime(2026, 12, 26, 12, 0, 0, tzinfo=dt.timezone.utc)


class _FakeAssignment:
    def __init__(self, endpoint: str, accel: str | None = "G4", token: str = "tok-1", url: str = "https://rt.test") -> None:
        self.endpoint = endpoint
        self.accelerator = _FakeEnum(accel, accel) if accel is not None else None
        self.variant = _FakeEnum("GPU", "GPU")
        self.machine_shape = _FakeEnum("STANDARD", "Standard")
        self.runtime_proxy_info = _FakeProxyInfo(token, url)


def _install_fake_colab_modules(assignments: list[_FakeAssignment]) -> tuple[dict[str, object], dict[str, types.ModuleType | None]]:
    """Install minimal fake google.auth / colab_cli modules to verify exact import contracts."""
    state: dict[str, object] = {"auth_session_calls": 0, "refresh_calls": 0}
    saved: dict[str, types.ModuleType | None] = {}
    mod_names = [
        "google",
        "google.auth",
        "google.auth.transport",
        "google.auth.transport.requests",
        "google.oauth2",
        "google.oauth2.credentials",
        "colab_cli",
        "colab_cli.client",
    ]
    for name in mod_names:
        saved[name] = sys.modules.get(name)

    google_mod = types.ModuleType("google")
    auth_mod = types.ModuleType("google.auth")
    transport_mod = types.ModuleType("google.auth.transport")
    req_mod = types.ModuleType("google.auth.transport.requests")
    oauth2_mod = types.ModuleType("google.oauth2")
    creds_mod = types.ModuleType("google.oauth2.credentials")
    colab_pkg = types.ModuleType("colab_cli")
    client_mod = types.ModuleType("colab_cli.client")

    class _FakeRequest:
        pass

    class _FakeAuthorizedSession:
        def __init__(self, creds: object) -> None:
            state["auth_session_calls"] = int(state["auth_session_calls"]) + 1
            self.creds = creds

    class _FakeCredentials:
        def __init__(self, data: dict[str, object]) -> None:
            self.data = dict(data)
            self.valid = bool(data.get("valid", True))
            self.expired = bool(data.get("expired", False))
            self.refresh_token = data.get("refresh_token", "")

        @classmethod
        def from_authorized_user_info(cls, info: dict[str, object]) -> "_FakeCredentials":
            return cls(info)

        def refresh(self, _req: object) -> None:
            state["refresh_calls"] = int(state["refresh_calls"]) + 1
            self.valid = True
            self.expired = False
            self.data["valid"] = True
            self.data["expired"] = False

        def to_json(self) -> str:
            return json.dumps(self.data)

    class _FakeProd:
        pass

    class _FakeClient:
        def __init__(self, _env: object, session: object) -> None:
            if not isinstance(session, _FakeAuthorizedSession):
                raise TypeError("expected google.auth.transport.requests.AuthorizedSession")
            self.session = session

        def list_assignments(self) -> list[_FakeAssignment]:
            return list(assignments)

    req_mod.Request = _FakeRequest  # type: ignore[attr-defined]
    req_mod.AuthorizedSession = _FakeAuthorizedSession  # type: ignore[attr-defined]
    creds_mod.Credentials = _FakeCredentials  # type: ignore[attr-defined]
    client_mod.Client = _FakeClient  # type: ignore[attr-defined]
    client_mod.Prod = _FakeProd  # type: ignore[attr-defined]

    sys.modules["google"] = google_mod
    sys.modules["google.auth"] = auth_mod
    sys.modules["google.auth.transport"] = transport_mod
    sys.modules["google.auth.transport.requests"] = req_mod
    sys.modules["google.oauth2"] = oauth2_mod
    sys.modules["google.oauth2.credentials"] = creds_mod
    sys.modules["colab_cli"] = colab_pkg
    sys.modules["colab_cli.client"] = client_mod
    return state, saved


def _restore_modules(saved: dict[str, types.ModuleType | None]) -> None:
    for name, mod in saved.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod


class ColabAdoptTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg_dir = Path(self._tmp.name)
        self._old_env = os.environ.get("COLAB_CLI_CONFIG_DIR")
        os.environ["COLAB_CLI_CONFIG_DIR"] = str(self.cfg_dir)

    def tearDown(self) -> None:
        if self._old_env is None:
            os.environ.pop("COLAB_CLI_CONFIG_DIR", None)
        else:
            os.environ["COLAB_CLI_CONFIG_DIR"] = self._old_env
        self._tmp.cleanup()

    def _seed_account(self, account: str = "acc1", oauth: dict[str, object] | None = None, sessions: dict[str, object] | None = None) -> Path:
        acct_dir = self.cfg_dir / "accounts" / account
        acct_dir.mkdir(parents=True, exist_ok=True)
        (acct_dir / "oauth_token.json").write_text(
            json.dumps(oauth or {"valid": True, "expired": False, "refresh_token": "rt-1"}),
            encoding="utf-8",
        )
        if sessions is not None:
            (acct_dir / "sessions.json").write_text(json.dumps(sessions), encoding="utf-8")
        return acct_dir

    def test_adopt_orphan_g4_uses_google_authorized_session_and_prunes_stale(self) -> None:
        acct_dir = self._seed_account(
            "acc1",
            oauth={"valid": False, "expired": True, "refresh_token": "rt-refresh"},
            sessions={
                "dead_old": {"name": "dead_old", "endpoint": "m-s-dead"},
            },
        )
        assignments = [
            _FakeAssignment("m-s-t4", accel="T4"),
            _FakeAssignment("m-s-g4-orphan", accel="G4", token="rt-tok", url="https://proxy.g4.test"),
        ]
        state, saved = _install_fake_colab_modules(assignments)
        try:
            rc, msg = colab_adopt.adopt(account="acc1", session="g4_unbound", endpoint=None, dry_run=False)
        finally:
            _restore_modules(saved)

        self.assertEqual(rc, 0, msg)
        self.assertIn("adopted G4 endpoint m-s-g4-orphan as g4_unbound", msg)
        self.assertEqual(state["auth_session_calls"], 1)
        self.assertEqual(state["refresh_calls"], 1)

        sess_file = acct_dir / "sessions.json"
        self.assertTrue(sess_file.is_file())
        mode = stat.S_IMODE(sess_file.stat().st_mode)
        self.assertEqual(mode, 0o600)
        data = json.loads(sess_file.read_text(encoding="utf-8"))
        self.assertNotIn("dead_old", data)
        self.assertIn("g4_unbound", data)
        self.assertEqual(data["g4_unbound"]["endpoint"], "m-s-g4-orphan")
        self.assertEqual(data["g4_unbound"]["token"], "rt-tok")
        self.assertEqual(data["g4_unbound"]["accelerator"], "G4")

    def test_dry_run_does_not_write_sessions_file(self) -> None:
        acct_dir = self._seed_account("acc1")
        _, saved = _install_fake_colab_modules([_FakeAssignment("m-s-dry", accel="G4")])
        try:
            rc, msg = colab_adopt.adopt(account="acc1", session="g4_dry", endpoint=None, dry_run=True)
        finally:
            _restore_modules(saved)
        self.assertEqual(rc, 0, msg)
        self.assertIn("would adopt", msg)
        self.assertFalse((acct_dir / "sessions.json").exists())

    def test_already_adopted_and_foreign_session_isolation(self) -> None:
        self._seed_account(
            "acc1",
            sessions={
                "g4_main": {"name": "g4_main", "endpoint": "m-s-g4-1"},
                "g4_other": {"name": "g4_other", "endpoint": "m-s-g4-2"},
            },
        )
        _, saved = _install_fake_colab_modules([
            _FakeAssignment("m-s-g4-1", accel="G4"),
            _FakeAssignment("m-s-g4-2", accel="G4"),
        ])
        try:
            rc_same, msg_same = colab_adopt.adopt(account="acc1", session="g4_main", endpoint="m-s-g4-1", dry_run=False)
            rc_foreign, msg_foreign = colab_adopt.adopt(account="acc1", session="g4_new", endpoint="m-s-g4-2", dry_run=False)
        finally:
            _restore_modules(saved)
        self.assertEqual(rc_same, 0, msg_same)
        self.assertIn("already adopted", msg_same)
        self.assertEqual(rc_foreign, 1, msg_foreign)

    def test_invalid_account_and_empty_session_rejected(self) -> None:
        rc_empty, _ = colab_adopt.adopt(account="acc1", session="   ", endpoint=None, dry_run=True)
        self.assertEqual(rc_empty, 2)
        with self.assertRaises(ValueError):
            colab_adopt.adopt(account="../escape", session="g4", endpoint=None, dry_run=True)

    def test_none_accelerator_and_trailing_slash_endpoint_normalization(self) -> None:
        acct_dir = self._seed_account(
            "acc1",
            sessions={
                "g4_existing": {"name": "g4_existing", "endpoint": "m-s-g4-1/"},
            },
        )
        assignments = [
            _FakeAssignment("m-s-cpu", accel=None),
            _FakeAssignment("m-s-g4-1", accel="G4"),
            _FakeAssignment("m-s-g4-2/", accel="G4", token="tok-2"),
        ]
        _, saved = _install_fake_colab_modules(assignments)
        try:
            rc_keep, msg_keep = colab_adopt.adopt(account="acc1", session="g4_existing", endpoint="m-s-g4-1/", dry_run=False)
            rc_new, msg_new = colab_adopt.adopt(account="acc1", session="g4_second", endpoint=None, dry_run=False)
        finally:
            _restore_modules(saved)
        self.assertEqual(rc_keep, 0, msg_keep)
        self.assertIn("already adopted", msg_keep)
        self.assertEqual(rc_new, 0, msg_new)
        data = json.loads((acct_dir / "sessions.json").read_text(encoding="utf-8"))
        # Existing record with trailing slash must NOT be pruned when server omits slash.
        self.assertIn("g4_existing", data)
        self.assertIn("g4_second", data)

    def test_sessions_lock_serializes_write_across_atomic_replace(self) -> None:
        acct_dir = self._seed_account("acc1")
        lock_path = acct_dir / "sessions.json.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        events: list[tuple[str, float]] = []
        _, saved = _install_fake_colab_modules([_FakeAssignment("m-s-g4-lock", accel="G4")])

        def _worker() -> None:
            rc, _ = colab_adopt.adopt(account="acc1", session="g4_lock", endpoint=None, dry_run=False)
            events.append((f"done:{rc}", time.monotonic()))

        try:
            t = threading.Thread(target=_worker)
            t.start()
            time.sleep(0.12)
            # Worker must block on sessions.json.lock until we unlock.
            self.assertEqual(events, [])
            events.append(("unlock", time.monotonic()))
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            fd = -1
            t.join(timeout=5.0)
        finally:
            if fd >= 0:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            _restore_modules(saved)

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0][0], "unlock")
        self.assertEqual(events[1][0], "done:0")
        self.assertGreaterEqual(events[1][1], events[0][1])
        self.assertEqual(stat.S_IMODE(lock_path.stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
