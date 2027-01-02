#!/usr/bin/env python3
"""One bounded G4 allocation, inside the installed colab-cli account context.

The shell owns pacing and the account lock. This module owns request identity.
Exit 0: registered in the CLI, 20: retry after backoff, 21: pause. A pending
journal is never permission to submit another creation request.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path

PUBLIC = "https://colaboratory.googleapis.com/v1beta/"
SPEC = dict(variant="VARIANT_GPU", accelerator="G4", shape="SHAPE_STANDARD")
RETRY = 20
PAUSE = 21
REASONS = frozenset(
    {
        "NO_RUNTIMES",
        "TOO_MANY_ACTIVE_RUNTIMES",
        "QUOTA_EXCEEDED_USAGE_TIME",
        "DENYLISTED",
        "SERVICE_DISABLED",
        "USER_PROJECT_DENIED",
        "ACCESS_TOKEN_SCOPE_INSUFFICIENT",
        "RATE_LIMIT_EXCEEDED",
        "QUOTA_EXCEEDED",
        "ACCELERATOR_UNAVAILABLE",
    }
)


def event(value):
    print("[g4-allocator]", value, flush=True)


def reason(error):
    for detail in [error, *error.get("details", [])]:
        if isinstance(detail, dict) and detail.get("reason") in REASONS:
            return detail["reason"]
    return "UNKNOWN"


class Refusal(Exception):
    def __init__(self, code, why):
        self.code = code
        self.why = why
        super().__init__(why)


class Google:
    """Use CLI authentication and StateStore; never log response bodies or URLs."""

    def __init__(self, state, project):
        from colab_cli.client import Accelerator, Shape, Variant

        self.state = state
        self.client = state.client
        self.client.use_public_api = False  # CLI binding requires the tunnel endpoint
        self.project = project
        self.args = (Variant.GPU, Accelerator.G4, Shape.STANDARD)

    def check_eligibility(self):
        from pydantic import BaseModel

        class Eligibility(BaseModel):
            eligibleGpus: list[str] | None = None
            currentBalance: float

        info = self.client._issue_request(
            self.client.colab_domain.rstrip("/") + "/tun/m/ccu-info",
            schema=Eligibility,
            timeout=12,
        )
        if info.currentBalance <= 0:
            raise Refusal(403, "QUOTA_EXCEEDED_USAGE_TIME")
        if info.eligibleGpus is not None and "G4" not in info.eligibleGpus:
            raise Refusal(403, "NOT_ELIGIBLE")

    def public(self, path, **params):
        """All public queries, including the runtimes collection, are read-only."""
        return self._request("GET", path, params)

    def create_runtime(self, request):
        if str(uuid.UUID(request, version=4)) != request:
            raise ValueError("expected a canonical allocation UUID4")
        return self._request(
            "POST", "runtimes", {"requestId": request, "runtimeId": "g4-" + request}
        )

    def _request(self, method, path, params):
        headers = {"X-Goog-User-Project": self.project} if self.project else {}
        response = self.client.session.request(
            method,
            PUBLIC + path,
            headers=headers,
            params=params,
            timeout=40,
            allow_redirects=False,
            json={"runtimeSpec": SPEC} if method == "POST" else None,
        )
        if method == "POST":
            ms = int(response.elapsed.total_seconds() * 1000)
            print(
                f"[alloc-http] POST HTTP {response.status_code} elapsed_ms={ms}",
                flush=True,
            )
        if not 200 <= response.status_code < 300:
            wait = response.headers.get("Retry-After", "")
            if re.fullmatch(r"[0-9]{1,9}", wait):
                event("Retry-After: " + wait)
            try:
                why = reason(response.json().get("error", {}))
            except (ValueError, AttributeError, TypeError):
                why = "UNKNOWN"
            raise Refusal(response.status_code, why)
        return response.json()

    def lookup(self, request):
        return self.client._get_assignment(uuid.UUID(request), *self.args)

    def submit(self, request, pending):
        from colab_cli.client import ColabRequestError

        try:
            return self.client._post_assignment(
                uuid.UUID(request), pending.token, *self.args
            )
        except ColabRequestError as exc:
            try:
                body = json.loads(self.client._strip_xssi_prefix(exc.response.text))
                why = reason(body.get("error", body))
            except (ValueError, AttributeError, TypeError):
                why = "UNKNOWN"
            raise Refusal(exc.response.status_code, why) from None

    def live(self):
        return self.client.list_assignments()

    def register(self, session, target):
        from colab_cli.state import SessionState

        store = self.state.store
        for name, other in store.list().items():
            if (name == session) != (other.endpoint == target.endpoint):
                raise Refusal(409, "SESSION_CONFLICT")
        info = target.runtime_proxy_info
        store.add(
            SessionState(
                name=session,
                endpoint=target.endpoint,
                token=info.token,
                url=info.url,
                token_expires_at=info.expires_at(),
                variant="GPU",
                accelerator="G4",
                machine_shape="STANDARD",
            )
        )


def write_json(path, data):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".alloc-")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(tmp).unlink(missing_ok=True)


class Allocator:
    def __init__(self, api, path, account, session, project="", window=120, interval=5):
        self.api = api
        self.path = path
        self.owner = {"account": account, "session": session}
        self.project = project
        self.window = window
        self.interval = interval
        self.job = {}

    def save(self, **fields):
        self.job.update(fields)
        write_json(self.path, self.job)

    def history(self, request, result):
        # Rolling accounting local to this instance/account. Keep only timestamps,
        # random IDs and outcomes. Neither a stock signal nor Google's quota usage.
        path = self.path.with_name("allocation_history.json")
        now = int(time.time())
        rows = json.loads(path.read_text()) if path.exists() else []
        rows = [r for r in rows if now - r["time"] < 86400]
        ours = [r for r in rows if r["account"] == self.owner["account"]]
        if result == "SUBMITTED":
            for label, seconds in [("4H", 14400), ("24H", 86400)]:
                limit = int(os.getenv("COLAB_ALLOC_MAX_POSTS_" + label, "0"))
                if limit < 0 or (
                    limit and sum(now - r["time"] < seconds for r in ours) >= limit
                ):
                    raise Refusal(400, "LOCAL_BUDGET_" + label)
            row = dict(
                account=self.owner["account"], time=now, request=request, result=result
            )
            rows.append(row)
            ours.append(row)
        else:
            for row in ours:
                if row["request"] == request:
                    row["result"] = result
        write_json(path, rows)
        success = sum(r["result"] == "REGISTERED" for r in ours)
        event(f"history={success}/{len(ours)}")

    def finish(self, why, code):
        self.history(self.job["request"], why)
        self.path.unlink(missing_ok=True)
        event("result=" + why)
        return code

    def choose(self, mode):
        if mode not in ("auto", "public", "tunnel"):
            raise Refusal(400, "INVALID_BACKEND")
        if mode != "tunnel":
            try:
                specs = self.api.public("runtimespecs").get("runtimeSpecs", [])
                if not any(s.get("eligible") and s.get("key") == SPEC for s in specs):
                    raise Refusal(403, "NOT_ELIGIBLE")
                return "public"
            except Refusal as exc:
                # Never switch after a POST or when a configured project fails.
                if not (
                    mode == "auto"
                    and not self.project
                    and exc.code == 403
                    and exc.why == "SERVICE_DISABLED"
                ):
                    raise
                event("public=SERVICE_DISABLED fallback=tunnel")
        self.api.check_eligibility()
        return "tunnel"

    def run(self, mode, action="acquire"):
        if action == "probe":
            event("eligible=G4 backend=" + self.choose(mode))
            return 0
        if self.path.exists():
            self.job = json.loads(self.path.read_text())
            if (
                any(self.job[k] != v for k, v in self.owner.items())
                or self.job["backend"] not in ("public", "tunnel")
                or self.job["project"] != self.project
                or str(uuid.UUID(self.job["request"], version=4)) != self.job["request"]
            ):
                raise Refusal(409, "IDENTITY_MISMATCH")
            event("resume=" + self.job["backend"])
            return self.reconcile()
        if action == "settle":
            return RETRY
        backend = self.choose(mode)
        event("backend=" + backend)
        request = str(uuid.uuid4())
        # Empty baseline is mandatory. A new unnamed VM alone never proves ownership.
        if self.api.live():
            raise Refusal(409, "FOREIGN_SESSION")
        if backend == "tunnel":
            pending = self.api.lookup(request)
            if getattr(pending, "endpoint", None):
                raise Refusal(409, "UNEXPECTED_ASSIGNMENT")
        self.history(request, "SUBMITTED")
        self.save(
            **self.owner,
            backend=backend,
            request=request,
            project=self.project,
            started=int(time.time()),
        )
        event("submit=" + backend)
        try:
            if backend == "public":
                op = self.api.create_runtime(request)
            else:
                reply = self.api.submit(request, pending)
        except Refusal as exc:
            if exc.code in (400, 401, 403, 429) or exc.why in (
                "DENYLISTED",
                "QUOTA_EXCEEDED_USAGE_TIME",
                "TOO_MANY_ACTIVE_RUNTIMES",
            ):
                return self.reject(exc)
            event(f"uncertain=HTTP_{exc.code}")
            return self.reconcile()
        except (OSError, TimeoutError):
            event("uncertain=NETWORK")
            return self.reconcile()
        if backend == "public":
            return self.operation(op)
        self.save(endpoint=reply.endpoint)
        return self.bind(endpoint=reply.endpoint)

    def reject(self, exc):
        if exc.code == 429 or exc.why == "RATE_LIMIT_EXCEEDED":
            event("HTTP 429")
            return self.finish("RATE_LIMIT_EXCEEDED", RETRY)
        fallback = "OPERATION_REFUSED" if exc.code == 409 else f"HTTP_{exc.code}"
        return self.finish(exc.why if exc.why != "UNKNOWN" else fallback, PAUSE)

    def operation(self, op):
        if op.get("done"):
            if "error" in op:
                why = reason(op["error"])
                if why in ("NO_RUNTIMES", "ACCELERATOR_UNAVAILABLE"):
                    return self.finish(why, RETRY)
                if (
                    op["error"].get("code") == 6
                ):  # ALREADY_EXISTS: verify our exact runtime
                    return self.runtime(self.api.public(self.runtime_name()))
                return self.reject(Refusal(409, why))
            return self.runtime(op["response"])
        name = op["name"]
        if not re.fullmatch(r"operations/[a-zA-Z0-9._~-]+", name):
            raise Refusal(400, "INVALID_OPERATION")
        self.save(operation=name)
        return self.wait_operation()

    def wait_operation(self):
        name = self.job["operation"]
        if not re.fullmatch(r"operations/[a-zA-Z0-9._~-]+", name):
            raise Refusal(400, "INVALID_OPERATION")
        deadline = time.monotonic() + 200
        event("phase=OPERATION_WAIT")
        while time.monotonic() < deadline:
            op = self.api.public(name + ":wait", timeout="30s")
            if op.get("name", name) != name:
                raise Refusal(409, "OPERATION_MISMATCH")
            if op.get("done"):
                return self.operation(op)
            time.sleep(2)  # wait is best-effort and can return immediately
        event("result=OPERATION_PENDING")
        return RETRY

    def runtime_name(self):
        return "runtimes/g4-" + self.job["request"]

    def runtime(self, data):
        if data.get("name") != self.runtime_name() or data.get("runtimeSpec") != SPEC:
            raise Refusal(409, "RUNTIME_MISMATCH")
        return self.bind(url=data["connectionInfo"]["url"])

    def bind(self, *, endpoint=None, url=None):
        # Resolve the authoritative CLI assignment. Do not persist proxy credentials
        # in the request journal, even while waiting for eventual consistency.
        for delay in (0, 2, 4, 8):
            if delay:
                time.sleep(delay)
            found = [
                a
                for a in self.api.live()
                if (endpoint and a.endpoint == endpoint)
                or (url and a.runtime_proxy_info.url.rstrip("/") == url.rstrip("/"))
            ]
            if not found:
                continue
            if len(found) != 1 or getattr(found[0].accelerator, "value", None) != "G4":
                raise Refusal(409, "GPU_MISMATCH")
            self.api.register(self.owner["session"], found[0])
            return self.finish("REGISTERED", 0)
        event("result=REGISTRATION_PENDING")
        return RETRY

    def reconcile(self):
        if self.job["backend"] == "public":
            if "operation" in self.job:
                return self.wait_operation()
            # The create response was lost. GET only; a 404 is not a failed operation.
            event("phase=RUNTIME_LOOKUP")
            return self.runtime(self.api.public(self.runtime_name()))
        if self.job.get("endpoint"):
            return self.bind(endpoint=self.job["endpoint"])
        event("phase=SAME_NBH")
        deadline = time.monotonic() + self.window
        while True:
            assignment = self.api.lookup(self.job["request"])
            if getattr(assignment, "endpoint", None):
                self.save(endpoint=assignment.endpoint)
                return self.bind(endpoint=assignment.endpoint)
            occupied = bool(self.api.live())
            left = deadline - time.monotonic()
            if left <= 0:
                if occupied:
                    raise Refusal(409, "UNVERIFIED_SESSION")
                return self.finish("NO_ASSIGNMENT_OBSERVED", RETRY)
            time.sleep(min(left, self.interval))


def main():
    from colab_cli import cli
    from colab_cli.common import state
    from colab_ext import accounts

    account, session, directory, mode, action = sys.argv[1:]
    if action not in ("acquire", "settle", "probe"):
        return PAUSE
    project = os.getenv("COLAB_ALLOC_PROJECT", "").strip()
    if project and not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,62}", project):
        event("result=INVALID_PROJECT")
        return PAUSE
    path = Path(directory) / "allocation_request.json"
    os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "60")
    result = PAUSE

    @cli.app.command(name="g4-allocate")
    def allocate():
        nonlocal result
        if accounts.current_account() != account:
            raise Refusal(409, "ACCOUNT_MISMATCH")
        allocator = Allocator(
            Google(state, project),
            path,
            account,
            session,
            project,
            int(os.getenv("COLAB_ALLOC_POST_FAILURE_RECONCILE_SEC", "120")),
            max(
                1,
                int(os.getenv("COLAB_ALLOC_POST_FAILURE_RECONCILE_INTERVAL_SEC", "5")),
            ),
        )
        result = allocator.run(mode, action)

    sys.argv = ["colab", "-a", account, "g4-allocate"]
    try:
        cli.app(standalone_mode=False)
    except Refusal as exc:
        event(f"result={exc.why} HTTP {exc.code}")
        if exc.code == 429 or exc.code >= 500 or (exc.code == 404 and path.exists()):
            return RETRY
        return PAUSE
    except Exception as exc:
        # Never include Google error bodies, request URLs or CLI state in task logs.
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (400, 401, 403) or type(exc).__name__ == "RefreshError":
            event("result=ACCESS_ERROR")
            return PAUSE
        event(
            "result=PROBE_FAILED"
            if isinstance(exc, OSError) or status
            else "result=INVALID_STATE"
        )
        return RETRY if isinstance(exc, OSError) or status else PAUSE
    return result


if __name__ == "__main__":
    sys.exit(main())
