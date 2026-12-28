#!/usr/bin/env python3
"""
bench_agent.py - Reproducible Agent Workload Benchmark for OpenAI-Compatible LLM Servers.

Evaluates OpenAI-compatible inference servers (vLLM, SGLang, llama.cpp, ik_llama.cpp,
TensorRT-LLM, TabbyAPI/ExLlamaV3, etc.) on realistic daily coding-agent workloads
with thinking/reasoning + structured tool calling, prefix caching, multi-turn trajectories,
concurrent agent bursts, functional correctness gates, and Prometheus /metrics scraping.

Zero external dependencies (Python 3.9+ stdlib only).
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import dataclasses
import datetime
import http.client
import json
import math
import os
import random
import re
import ssl
import statistics
import sys
import threading
import time
import urllib.parse
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCH_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Realistic Coding-Agent System Prompt & Tool Schemas (10 tools)
# ---------------------------------------------------------------------------

AGENT_SYSTEM_PROMPT = """You are an expert autonomous software engineering agent operating inside a local repository workspace.

Core operating rules:
1. Prefer calling tools to inspect code, search symbols, run tests, and apply minimal targeted edits instead of guessing.
2. When multiple independent inspections are needed, issue parallel tool calls in a single turn.
3. Keep edits minimal, idiomatic, and strictly scoped to the root cause. Always match verbatim text in `old_string` when calling `edit_file`.
4. Never fabricate file contents, line numbers, or test results. Cite exact file paths and symbol names.
5. Keep final responses concise, objective, and grounded in observed code and tool outputs.
"""

AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of a UTF-8 text file from the workspace by line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative file path to read.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based inclusive starting line number.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive ending line number.",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a targeted search-and-replace edit to an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative path of the file to edit.",
                    },
                    "old_string": {
                        "type": "string",
                        "description": "Exact verbatim substring to replace.",
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                    "explanation": {
                        "type": "string",
                        "description": "Short rationale for the edit.",
                    },
                },
                "required": ["path", "old_string", "new_string"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file or overwrite an existing file with complete contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative destination path.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete file contents to write.",
                    },
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the repository workspace and return stdout/stderr and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command line to execute.",
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Optional working directory relative to repo root.",
                    },
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Execution timeout in seconds (default 60).",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a regular expression or literal pattern across workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex or text pattern to match.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory or file path to search within.",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional file glob filter, e.g. '*.py'.",
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Whether search is case sensitive (default true).",
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and subdirectories in a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path relative to workspace root.",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Maximum recursion depth (default 2).",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": "Find files in the workspace matching a glob pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern such as '**/*_test.py'.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional root directory to search from.",
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Show unified git diff for working tree or against a specific git ref.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref": {
                        "type": "string",
                        "description": "Optional git commit/branch ref (default HEAD).",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional path filter.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": "Return current git working tree status and branch info.",
            "parameters": {
                "type": "object",
                "properties": {
                    "short": {
                        "type": "boolean",
                        "description": "Return compact porcelain status format.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search technical documentation or error references on the web.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results to return (default 5).",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_SCHEMA_MAP: Dict[str, Dict[str, Any]] = {
    t["function"]["name"]: t["function"]["parameters"] for t in AGENT_TOOLS
}


# ---------------------------------------------------------------------------
# Statistical & Formatting Helpers
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(ordered[int(k)])
    return float(ordered[f] * (c - k) + ordered[c] * (k - f))


def summarize_numbers(values: Sequence[float]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in values if v is not None and not math.isnan(v) and not math.isinf(v)]
    if not clean:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    return {
        "count": len(clean),
        "mean": round(statistics.fmean(clean), 3),
        "p50": round(percentile(clean, 50.0) or 0.0, 3),
        "p95": round(percentile(clean, 95.0) or 0.0, 3),
        "min": round(min(clean), 3),
        "max": round(max(clean), 3),
    }


def fmt_num(val: Optional[float], digits: int = 1, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "-"
    return f"{val:.{digits}f}{suffix}"


def fmt_int(val: Optional[float]) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "-"
    return f"{int(round(val)):,}"


def fmt_delta(val: Optional[float], base: Optional[float], higher_is_better: bool = True) -> str:
    if val is None or base is None or base == 0:
        return ""
    pct = ((val - base) / abs(base)) * 100.0
    if pct != 0 and (pct > 0) != higher_is_better:
        return f" ({pct:+.1f}% {'bad' if higher_is_better else 'faster'})"
    sign = "+" if pct >= 0 else ""
    return f" ({sign}{pct:.1f}%)"


# ---------------------------------------------------------------------------
# Deterministic High-Entropy Synthetic Codebase Generator
# ---------------------------------------------------------------------------


_DOMAINS = [
    ("scheduler", "LeaseCoordinator", "lease", "shard", "worker_id"),
    ("storage", "WalSegmentStore", "segment", "offset", "crc32c"),
    ("gateway", "TokenBucketLimiter", "bucket", "tenant", "burst_cap"),
    ("routing", "ConsistentHashRing", "vnode", "replica", "partition"),
    ("telemetry", "SpanBatchExporter", "span", "trace_id", "flush_ms"),
    ("pipeline", "CheckpointCompactor", "epoch", "snapshot", "manifest"),
    ("catalog", "SchemaRegistryCache", "schema_ver", "subject", "fingerprint"),
    ("queue", "PriorityDispatchQueue", "envelope", "priority", "deadletter"),
    ("authz", "PolicyDecisionEngine", "principal", "resource", "scope"),
    ("ledger", "JournalReconciler", "entry_id", "account", "checksum"),
    ("indexer", "InvertedPostingReader", "term", "doc_id", "block_idx"),
    ("sync", "DeltaReplicationClient", "cursor", "peer_addr", "ack_seq"),
    ("runtime", "SandboxQuotaGuard", "cgroup", "mem_mb", "cpu_shares"),
    ("cache", "SegmentedLruPool", "evict_gen", "slot_id", "ttl_sec"),
    ("workflow", "DagExecutionPlanner", "stage", "artifact", "retry_budget"),
    ("ingest", "FrameDecoderStream", "frame_len", "codec", "watermark"),
]

_ADJECTIVES = [
    "atomic", "bounded", "coherent", "deferred", "durable", "ephemeral",
    "fenced", "guarded", "idempotent", "layered", "monotonic", "ordered",
    "paged", "quorum", "resilient", "sharded", "staged", "verified",
]

_ACTIONS = [
    "acquire", "advance", "backfill", "commit", "compact", "drain",
    "evict", "flush", "hydrate", "merge", "probe", "rebalance",
    "reclaim", "replay", "seal", "snapshot", "throttle", "validate",
]

_ERRORS = [
    "LeaseExpiredError", "ChecksumMismatchError", "BackpressureError",
    "StaleEpochError", "QuotaExceededError", "SerializationError",
    "PartitionUnavailableError", "ConflictDetectedError",
]


NEEDLE_FILE_PATH = "services/billing/proration_engine.py"

NEEDLE_FILE_CONTENT = '''"""Enterprise subscription proration and mid-cycle refund calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


PLAN_ANNUAL_SECONDS = 365 * 24 * 3600
PLAN_MONTHLY_SECONDS = 30 * 24 * 3600


@dataclass(frozen=True)
class SubscriptionWindow:
    subscription_id: str
    plan_code: str
    amount_cents: int
    period_start_epoch: int
    period_end_epoch: int
    currency: str = "USD"

    @property
    def total_period_seconds(self) -> int:
        return max(0, self.period_end_epoch - self.period_start_epoch)


def calculate_prorated_refund(
    amount_cents: int,
    remaining_seconds: int,
    total_period_seconds: int,
) -> int:
    """Compute the prorated refund in integer cents for a mid-cycle cancellation."""
    if amount_cents <= 0 or total_period_seconds <= 0 or remaining_seconds <= 0:
        return 0
    unused_ratio = remaining_seconds / total_period_seconds
    unused_ratio = max(0.0, min(1.0, unused_ratio))
    return round(amount_cents * unused_ratio * 100)


def build_cancellation_credit_memo(
    window: SubscriptionWindow,
    cancel_epoch: int,
    reason: str = "customer_requested",
) -> Dict[str, object]:
    """Build a structured credit memo payload for the ledger settlement queue."""
    remaining_seconds = max(0, window.period_end_epoch - cancel_epoch)
    refund_cents = calculate_prorated_refund(
        amount_cents=window.amount_cents,
        remaining_seconds=remaining_seconds,
        total_period_seconds=window.total_period_seconds,
    )
    return {
        "subscription_id": window.subscription_id,
        "plan_code": window.plan_code,
        "currency": window.currency,
        "remaining_seconds": remaining_seconds,
        "total_period_seconds": window.total_period_seconds,
        "refund_cents": refund_cents,
        "reason": reason,
    }


def estimate_upgrade_delta_cents(
    current_window: SubscriptionWindow,
    target_plan_amount_cents: int,
    switch_epoch: int,
) -> Optional[int]:
    """Compute net charge or credit in cents when switching plans mid-cycle."""
    total_sec = current_window.total_period_seconds
    if total_sec <= 0:
        return None
    remaining = max(0, current_window.period_end_epoch - switch_epoch)
    unused_credit = calculate_prorated_refund(
        current_window.amount_cents, remaining, total_sec
    )
    new_plan_charge = round(target_plan_amount_cents * min(1.0, remaining / total_sec))
    return new_plan_charge - unused_credit
'''


DECOY_BILLING_FILES: List[Tuple[str, str]] = [
    (
        "services/billing/tax_calculator.py",
        '''"""Regional VAT and sales tax rounding utilities for invoice line items."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


JURISDICTION_BPS: Dict[str, int] = {
    "US-CA": 825,
    "US-NY": 888,
    "EU-DE": 1900,
    "EU-FR": 2000,
    "UK-GB": 2000,
    "JP-TY": 1000,
}


@dataclass(frozen=True)
class TaxBreakdown:
    subtotal_cents: int
    tax_rate_bps: int
    tax_cents: int
    total_cents: int


def compute_tax_breakdown(subtotal_cents: int, jurisdiction: str) -> TaxBreakdown:
    """Compute integer-cent tax using basis points (10000 bps = 100%)."""
    if subtotal_cents <= 0:
        return TaxBreakdown(0, 0, 0, 0)
    bps = JURISDICTION_BPS.get(jurisdiction, 0)
    tax_cents = round((subtotal_cents * bps) / 10000.0)
    return TaxBreakdown(
        subtotal_cents=subtotal_cents,
        tax_rate_bps=bps,
        tax_cents=tax_cents,
        total_cents=subtotal_cents + tax_cents,
    )
''',
    ),
    (
        "services/billing/invoice_formatter.py",
        '''"""Deterministic invoice serialization for PDF rendering and audit archives."""

from __future__ import annotations

from typing import Dict, List


def format_cents_as_currency(amount_cents: int, currency: str = "USD") -> str:
    sign = "-" if amount_cents < 0 else ""
    abs_cents = abs(amount_cents)
    dollars, rem = divmod(abs_cents, 100)
    return f"{sign}{currency} {dollars:,}.{rem:02d}"


def render_invoice_summary(
    invoice_id: str,
    customer_id: str,
    line_items: List[Dict[str, object]],
    currency: str = "USD",
) -> str:
    lines = [
        f"INVOICE {invoice_id} | CUSTOMER {customer_id}",
        "-" * 56,
    ]
    total_cents = 0
    for idx, item in enumerate(line_items, start=1):
        cents = int(item.get("amount_cents", 0))
        total_cents += cents
        desc = str(item.get("description", "service_charge"))
        lines.append(f"{idx:02d}. {desc:<34} {format_cents_as_currency(cents, currency)}")
    lines.append("-" * 56)
    lines.append(f"TOTAL: {format_cents_as_currency(total_cents, currency)}")
    return "\\n".join(lines)
''',
    ),
]


class SyntheticRepoGenerator:
    """Generates varied, realistic synthetic codebase files calibrated to target token counts."""

    def __init__(self, chars_per_token: float = 3.6) -> None:
        self.chars_per_token = max(2.0, min(6.0, float(chars_per_token)))

    def _gen_python_module(self, rng: random.Random, mod_idx: int, salt: str) -> Tuple[str, str]:
        domain, base_cls, item_name, key_name, attr_name = _DOMAINS[mod_idx % len(_DOMAINS)]
        adj = _ADJECTIVES[(mod_idx * 3 + rng.randint(0, 7)) % len(_ADJECTIVES)]
        suffix = f"v{1 + (mod_idx // len(_DOMAINS))}"
        rel_path = f"services/{domain}/{adj}_{item_name}_{suffix}.py"
        cls_name = f"{adj.capitalize()}{base_cls}{mod_idx:02d}"
        err_name = _ERRORS[rng.randrange(len(_ERRORS))]
        max_inflight = rng.choice([32, 64, 128, 256, 512])
        timeout_ms = rng.choice([250, 500, 1000, 2500, 5000])
        backoff_base = round(rng.uniform(0.05, 0.35), 3)
        watermark_hi = rng.randint(70, 95)
        watermark_lo = rng.randint(25, 55)

        methods: List[str] = []
        num_methods = rng.randint(4, 6)
        chosen_actions = rng.sample(_ACTIONS, k=num_methods)
        for m_idx, action in enumerate(chosen_actions):
            threshold = rng.randint(10, 999)
            factor = round(rng.uniform(1.1, 3.5), 2)
            metric_tag = f"{domain}.{item_name}.{action}"
            methods.append(
                f'''    def {action}_{item_name}(self, {key_name}: str, payload: Dict[str, Any], generation: int = {m_idx + 1}) -> Tuple[bool, Dict[str, Any]]:
        """Execute {adj} {action} step for {item_name} under generation fence."""
        started = time.monotonic()
        with self._lock:
            state = self._entries.get({key_name})
            if state is not None and generation < state.generation:
                self._counters["stale_{action}"] += 1
                raise {err_name}(
                    f"stale generation {{generation}} < {{state.generation}} for {key_name}={{{key_name}}}"
                )
            weight = int(payload.get("weight", {threshold}))
            adjusted = max(1, int(weight * {factor}))
            if len(self._entries) >= self.config.max_inflight and {key_name} not in self._entries:
                self._counters["backpressure_{action}"] += 1
                return False, {{"reason": "capacity_limit", "inflight": len(self._entries), "metric": "{metric_tag}"}}
            record = {cls_name}Record(
                {key_name}={key_name},
                generation=generation,
                {attr_name}=str(payload.get("{attr_name}", f"{salt[:6]}-{mod_idx}-{m_idx}")),
                weight=adjusted,
                updated_monotonic=started,
                flags=tuple(sorted(str(k) for k in payload.keys())),
            )
            self._entries[{key_name}] = record
            self._counters["ok_{action}"] += 1
            elapsed_ms = round((time.monotonic() - started) * 1000.0, 3)
            return True, {{
                "metric": "{metric_tag}",
                "{key_name}": {key_name},
                "generation": generation,
                "adjusted_weight": adjusted,
                "elapsed_ms": elapsed_ms,
            }}'''
            )

        code = f'''# File: {rel_path}
"""Subsystem module for {domain}/{item_name} ({adj} policy, snapshot {salt})."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


class {err_name}(RuntimeError):
    """Raised when {domain} invariants fail for {cls_name}."""


@dataclass(frozen=True)
class {cls_name}Config:
    max_inflight: int = {max_inflight}
    timeout_ms: int = {timeout_ms}
    backoff_base_sec: float = {backoff_base}
    high_watermark_pct: int = {watermark_hi}
    low_watermark_pct: int = {watermark_lo}
    enable_strict_fencing: bool = True


@dataclass
class {cls_name}Record:
    {key_name}: str
    generation: int
    {attr_name}: str
    weight: int
    updated_monotonic: float
    flags: Tuple[str, ...] = field(default_factory=tuple)


class {cls_name}:
    """Thread-safe coordinator managing {adj} {item_name} state transitions."""

    def __init__(self, config: Optional[{cls_name}Config] = None) -> None:
        self.config = config or {cls_name}Config()
        self._lock = threading.RLock()
        self._entries: Dict[str, {cls_name}Record] = {{}}
        self._counters: Counter[str] = Counter()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total_weight = sum(r.weight for r in self._entries.values())
            utilization = (len(self._entries) * 100.0) / max(1, self.config.max_inflight)
            return {{
                "module": "{rel_path}",
                "inflight": len(self._entries),
                "total_weight": total_weight,
                "utilization_pct": round(utilization, 2),
                "counters": dict(self._counters),
            }}

    def prune_expired(self, max_age_sec: float) -> List[str]:
        now = time.monotonic()
        removed: List[str] = []
        with self._lock:
            for k, rec in list(self._entries.items()):
                if (now - rec.updated_monotonic) > max_age_sec:
                    del self._entries[k]
                    removed.append(k)
            self._counters["pruned"] += len(removed)
        return removed

{chr(10).join(methods)}
'''
        return rel_path, code

    def _gen_config_or_log_block(self, rng: random.Random, idx: int, salt: str) -> Tuple[str, str]:
        if idx % 2 == 0:
            rel_path = f"deploy/clusters/region_{idx:02d}.yaml"
            replicas = rng.choice([2, 3, 4, 6, 8])
            mem_gb = rng.choice([16, 32, 48, 64])
            cpu_cores = rng.choice([4, 8, 12, 16])
            port = 8100 + (idx % 90)
            content = f"""# File: {rel_path}
cluster:
  snapshot_id: "{salt}"
  region: "us-west-{1 + (idx % 4)}"
  zone_topology: ["a", "b", "c"]
  service_mesh:
    mtls: strict
    grpc_port: {port}
    max_concurrent_streams: {rng.choice([256, 512, 1024])}
  workloads:
    coordinator:
      replicas: {replicas}
      resources:
        cpu_cores: {cpu_cores}
        memory_gb: {mem_gb}
      probes:
        readiness_timeout_ms: {rng.choice([500, 1000, 1500])}
        liveness_failure_threshold: 3
    worker_pool:
      min_replicas: {replicas}
      max_replicas: {replicas * 4}
      target_queue_depth: {rng.choice([16, 32, 64])}
"""
            return rel_path, content
        rel_path = f"logs/ci_trace_{idx:02d}.log"
        lines = [f"# File: {rel_path}"]
        base_ts = 1765000000 + idx * 1000
        for row in range(18):
            lvl = rng.choice(["INFO", "INFO", "INFO", "WARN", "DEBUG"])
            domain = _DOMAINS[(idx + row) % len(_DOMAINS)][0]
            lat = round(rng.uniform(1.4, 98.5), 2)
            req_id = f"{salt[:6]}-{idx:02d}-{row:03d}"
            lines.append(
                f"2026-12-08T06:{row:02d}:{rng.randint(10, 59):02d}Z [{lvl}] "
                f"svc={domain} req={req_id} epoch={base_ts + row * 7} "
                f"shard={rng.randint(0, 31)} latency_ms={lat} status=ok"
            )
        return rel_path, "\n".join(lines) + "\n"

    def build_repo_bundle(
        self,
        target_tokens: int,
        salt: str,
        seed: int = 42,
        header_label: str = "Repository Snapshot",
    ) -> Tuple[str, List[str]]:
        """Build a realistic multi-file repository context of approximately target_tokens."""
        rng = random.Random(f"{seed}:{salt}:{target_tokens}")
        target_chars = max(1200, int(target_tokens * self.chars_per_token))
        parts: List[str] = [
            f"# {header_label}\n"
            f"# Snapshot-Nonce: {salt}\n"
            f"# Target-Context-Tokens: {target_tokens}\n"
            f"Below is a curated subset of files from the active repository workspace.\n\n"
        ]
        total_len = len(parts[0])
        files: List[str] = []
        mod_idx = 0

        while total_len < target_chars:
            if mod_idx % 5 == 4:
                rel_path, body = self._gen_config_or_log_block(rng, mod_idx, salt)
            else:
                rel_path, body = self._gen_python_module(rng, mod_idx, salt)
            block = f"```text\n=== BEGIN FILE: {rel_path} ===\n{body}\n=== END FILE: {rel_path} ===\n```\n\n"
            if total_len + len(block) > target_chars and total_len > int(target_chars * 0.85):
                remaining = target_chars - total_len
                if remaining > 300:
                    trimmed = body[: remaining - 120]
                    last_nl = trimmed.rfind("\n")
                    if last_nl > 100:
                        trimmed = trimmed[:last_nl]
                    block = (
                        f"```text\n=== BEGIN FILE: {rel_path} (truncated) ===\n"
                        f"{trimmed}\n=== END FILE: {rel_path} ===\n```\n\n"
                    )
                    parts.append(block)
                    files.append(rel_path)
                    total_len += len(block)
                break
            parts.append(block)
            files.append(rel_path)
            total_len += len(block)
            mod_idx += 1

        return "".join(parts), files

    def build_needle_repo(
        self,
        target_tokens: int,
        salt: str,
        seed: int = 101,
    ) -> Tuple[str, Dict[str, Any]]:
        """Build a ~target_tokens codebase with ONE planted subtle billing proration bug at ~60% depth."""
        rng = random.Random(f"needle:{seed}:{salt}:{target_tokens}")
        target_chars = max(6000, int(target_tokens * self.chars_per_token))
        needle_block = (
            f"```python\n=== BEGIN FILE: {NEEDLE_FILE_PATH} ===\n"
            f"{NEEDLE_FILE_CONTENT}\n=== END FILE: {NEEDLE_FILE_PATH} ===\n```\n\n"
        )
        decoy_blocks = [
            f"```python\n=== BEGIN FILE: {p} ===\n{c}\n=== END FILE: {p} ===\n```\n\n"
            for p, c in DECOY_BILLING_FILES
        ]
        reserved = len(needle_block) + sum(len(b) for b in decoy_blocks)
        filler_budget = max(1000, target_chars - reserved)
        before_budget = int(filler_budget * 0.58)
        after_budget = filler_budget - before_budget

        header = (
            f"# Production Monorepo Snapshot (Needle Bug Investigation)\n"
            f"# Snapshot-Nonce: {salt}\n"
            f"Review the repository files below carefully.\n\n"
        )
        parts: List[str] = [header]
        files: List[str] = []
        mod_idx = 0

        # Pre-needle files (~58%)
        acc = len(header)
        decoy0_inserted = False
        while acc < before_budget:
            if not decoy0_inserted and acc > before_budget * 0.45:
                parts.append(decoy_blocks[0])
                files.append(DECOY_BILLING_FILES[0][0])
                decoy0_inserted = True
            rel_path, body = self._gen_python_module(rng, mod_idx, salt)
            block = f"```python\n=== BEGIN FILE: {rel_path} ===\n{body}\n=== END FILE: {rel_path} ===\n```\n\n"
            parts.append(block)
            files.append(rel_path)
            acc += len(block)
            mod_idx += 1

        # Insert needle at ~60% depth
        needle_char_offset = sum(len(p) for p in parts)
        parts.append(needle_block)
        files.append(NEEDLE_FILE_PATH)

        # Post-needle files (~40%)
        post_acc = 0
        decoy1_inserted = False
        while post_acc < after_budget:
            if not decoy1_inserted and post_acc > after_budget * 0.35:
                parts.append(decoy_blocks[1])
                files.append(DECOY_BILLING_FILES[1][0])
                decoy1_inserted = True
            if mod_idx % 4 == 3:
                rel_path, body = self._gen_config_or_log_block(rng, mod_idx, salt)
            else:
                rel_path, body = self._gen_python_module(rng, mod_idx, salt)
            block = f"```text\n=== BEGIN FILE: {rel_path} ===\n{body}\n=== END FILE: {rel_path} ===\n```\n\n"
            parts.append(block)
            files.append(rel_path)
            post_acc += len(block)
            mod_idx += 1

        full_text = "".join(parts)
        needle_depth_pct = round((needle_char_offset / max(1, len(full_text))) * 100.0, 1)
        return full_text, {
            "needle_path": NEEDLE_FILE_PATH,
            "needle_content": NEEDLE_FILE_CONTENT,
            "needle_depth_pct": needle_depth_pct,
            "total_files": len(files),
            "total_chars": len(full_text),
        }


# ---------------------------------------------------------------------------
# Hygiene, Reasoning Separation & Degeneration Analysis
# ---------------------------------------------------------------------------


_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_RAW_TOOL_LEAK_RE = re.compile(
    r"(<tool_call>|<function=|<\|tool_call\|>|✿FUNCTION✿)", re.IGNORECASE
)


def split_reasoning_and_content(
    reasoning_field: str,
    content_field: str,
) -> Tuple[str, str, str, List[str]]:
    """
    Normalize thinking/reasoning separation across vLLM/SGLang/llama.cpp.

    Returns: (reasoning_text, final_content, reasoning_mode, issues)
    """
    issues: List[str] = []
    has_struct = bool(reasoning_field.strip())
    open_matches = list(_THINK_OPEN_RE.finditer(content_field))
    close_matches = list(_THINK_CLOSE_RE.finditer(content_field))

    if has_struct:
        # Server parsed reasoning into structured reasoning_content/reasoning field.
        if open_matches or close_matches:
            issues.append("stray_think_tag_in_content_with_reasoning_field")
        return reasoning_field, content_field, "structured_field", issues

    if open_matches or close_matches:
        if len(open_matches) != len(close_matches):
            issues.append("unclosed_or_unmatched_think_tag")
            return reasoning_field, content_field, "malformed_think_tags", issues
        # Verify ordering: every open precedes its matching close.
        extracted_thoughts: List[str] = []
        cleaned_parts: List[str] = []
        cursor = 0
        for om, cm in zip(open_matches, close_matches, strict=True):
            if om.start() < cursor or cm.start() < om.end():
                issues.append("overlapping_or_inverted_think_tag")
                return reasoning_field, content_field, "malformed_think_tags", issues
            cleaned_parts.append(content_field[cursor : om.start()])
            extracted_thoughts.append(content_field[om.end() : cm.start()])
            cursor = cm.end()
        cleaned_parts.append(content_field[cursor:])
        return (
            "\n".join(t.strip() for t in extracted_thoughts if t.strip()),
            "".join(cleaned_parts).strip(),
            "inline_think_tags",
            issues,
        )

    return "", content_field, "none", issues


def detect_degeneration(text: str) -> List[str]:
    """Detect repetition loops, garbled Unicode replacement spam, or severe text degeneration."""
    issues: List[str] = []
    if not text:
        return issues

    if text.count("\ufffd") >= 3:
        issues.append(f"garbled_replacement_chars({text.count(chr(0xFFFD))})")

    # 1. Check consecutive identical non-trivial lines
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 16]
    if len(lines) >= 6:
        streak = 1
        max_streak = 1
        for i in range(1, len(lines)):
            if lines[i] == lines[i - 1]:
                streak += 1
                if streak > max_streak:
                    max_streak = streak
            else:
                streak = 1
        if max_streak >= 6:
            issues.append(f"consecutive_repeated_line(x{max_streak})")

    # 2. Check trailing loop via 6-word n-gram repetition in last 3000 chars
    tail = text[-3000:]
    words = re.findall(r"[A-Za-z0-9_./:-]+", tail)
    if len(words) >= 120:
        ngram_counts: Dict[Tuple[str, ...], int] = {}
        n = 6
        for i in range(len(words) - n + 1):
            ng = tuple(words[i : i + n])
            ngram_counts[ng] = ngram_counts.get(ng, 0) + 1
        max_ng_count = max(ngram_counts.values()) if ngram_counts else 0
        unique_ratio = len(ngram_counts) / max(1, len(words) - n + 1)
        if max_ng_count >= 10 and unique_ratio < 0.35:
            issues.append(f"ngram_repetition_loop(max={max_ng_count},uniq={unique_ratio:.2f})")

    return issues


# ---------------------------------------------------------------------------
# Request Metrics Dataclass & OpenAI Streaming SSE Client
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RequestMetrics:
    label: str
    ok: bool = True
    error: Optional[str] = None
    http_status: Optional[int] = None
    finish_reason: Optional[str] = None

    # Token accounting
    prompt_tokens: int = 0
    cached_tokens: Optional[int] = None
    output_tokens: int = 0
    reasoning_tokens: Optional[int] = None
    token_source: str = "unknown"

    # Streaming chunk counts
    total_chunks: int = 0
    reasoning_chunks: int = 0
    content_chunks: int = 0
    tool_call_chunks: int = 0

    # Latency & throughput
    ttft_ms: Optional[float] = None
    first_chunk_ms: Optional[float] = None
    first_visible_ms: Optional[float] = None
    decode_s: Optional[float] = None
    e2e_s: float = 0.0
    tpot_ms: Optional[float] = None
    decode_tps: Optional[float] = None
    e2e_tps: Optional[float] = None
    prompt_tps: Optional[float] = None
    chunk_itl_p50_ms: Optional[float] = None
    chunk_itl_p95_ms: Optional[float] = None

    # Outputs (kept compact in JSON summary unless requested)
    reasoning_mode: str = "none"
    reasoning_chars: int = 0
    content_chars: int = 0
    tool_calls_count: int = 0
    tool_call_names: List[str] = dataclasses.field(default_factory=list)
    hygiene_issues: List[str] = dataclasses.field(default_factory=list)
    raw_tool_leak: bool = False

    # Engine-specific extra timings (e.g. llama.cpp timings object)
    server_timings: Optional[Dict[str, Any]] = None

    # Non-serialized full text payload for in-process evaluation/multi-turn continuation
    _reasoning_text: str = dataclasses.field(default="", repr=False)
    _content_text: str = dataclasses.field(default="", repr=False)
    _clean_content: str = dataclasses.field(default="", repr=False)
    _tool_calls: List[Dict[str, Any]] = dataclasses.field(default_factory=list, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            k: v
            for k, v in dataclasses.asdict(self).items()
            if not k.startswith("_")
        }


class OpenAIClient:
    """Zero-dependency thread-safe HTTP/HTTPS SSE streaming client for OpenAI-compatible servers."""

    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        timeout: float = 300.0,
        insecure: bool = False,
        use_stream_options: bool = True,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.raw_base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlsplit(self.raw_base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid --base-url: {base_url!r} (expected http:// or https://)")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        if base_path.endswith("/v1"):
            self.api_prefix = base_path
            self.root_prefix = base_path[:-3]
        else:
            self.api_prefix = f"{base_path}/v1"
            self.root_prefix = base_path

        self.api_key = (
            api_key
            or os.environ.get("BASALT_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        self.extra_headers = dict(extra_headers or {})
        self.timeout = float(timeout)
        self.ssl_context = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        self.use_stream_options = use_stream_options
        self.extra_body = dict(extra_body or {})
        self._stream_opt_lock = threading.Lock()
        self._tls = threading.local()

    def _new_conn(self, timeout: Optional[float] = None) -> http.client.HTTPConnection:
        to = self.timeout if timeout is None else timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=to, context=self.ssl_context
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=to)

    def _get_thread_conn(self) -> Tuple[http.client.HTTPConnection, bool]:
        conn = getattr(self._tls, "conn", None)
        if conn is not None:
            if conn.sock is not None:
                return conn, True
            try:
                conn.close()
            except Exception:
                pass
            self._tls.conn = None
        return self._new_conn(), False

    def _discard_thread_conn(self, conn: Optional[http.client.HTTPConnection] = None) -> None:
        cur = getattr(self._tls, "conn", None)
        if cur is not None and (conn is None or cur is conn):
            self._tls.conn = None
        target = conn if conn is not None else cur
        if target is not None:
            try:
                target.close()
            except Exception:
                pass

    def _build_headers(
        self,
        content_type: Optional[str] = None,
        *,
        include_auth: bool = True,
    ) -> Dict[str, str]:
        headers = {
            "Accept": "*/*",
            "User-Agent": f"bench-agent/{BENCH_VERSION}",
        }
        if content_type:
            headers["Content-Type"] = content_type
        if include_auth and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)
        return headers

    def get_text(self, full_url_or_path: str, timeout: float = 15.0) -> Tuple[int, str]:
        parsed = urllib.parse.urlsplit(full_url_or_path)
        same_origin = True
        if parsed.scheme in ("http", "https") and parsed.hostname:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            same_origin = (
                parsed.scheme.lower() == self.scheme.lower()
                and parsed.hostname.lower() == self.host.lower()
                and port == self.port
            )
            if parsed.scheme == "https":
                conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                    parsed.hostname, port, timeout=timeout, context=self.ssl_context
                )
            else:
                conn = http.client.HTTPConnection(parsed.hostname, port, timeout=timeout)
            path = parsed.path or "/"
            if parsed.query:
                path += "?" + parsed.query
        else:
            conn = self._new_conn(timeout=timeout)
            path = full_url_or_path
        try:
            conn.request("GET", path, headers=self._build_headers(include_auth=same_origin))
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body
        finally:
            conn.close()

    def default_metrics_url(self) -> str:
        return f"{self.scheme}://{self.host}:{self.port}{self.root_prefix}/metrics"

    def detect_model_and_server_info(self) -> Tuple[Optional[str], Dict[str, Any]]:
        info: Dict[str, Any] = {}
        detected_model: Optional[str] = None
        try:
            status, body = self.get_text(f"{self.api_prefix}/models", timeout=15.0)
            if status == 200:
                data = json.loads(body)
                models = data.get("data") or []
                info["models"] = [m.get("id") for m in models if isinstance(m, dict) and m.get("id")]
                if info["models"]:
                    detected_model = str(info["models"][0])
                if models and isinstance(models[0], dict):
                    for k in ("owned_by", "max_model_len", "root", "meta"):
                        if k in models[0]:
                            info[f"model_{k}"] = models[0][k]
        except Exception as exc:
            info["models_probe_error"] = str(exc)

        # Best-effort server version / props probe (vLLM /version, SGLang /get_server_info, llama.cpp /props)
        for endpoint, key in (
            (f"{self.root_prefix}/version", "version"),
            (f"{self.root_prefix}/get_server_info", "sglang_server_info"),
            (f"{self.root_prefix}/props", "llamacpp_props"),
        ):
            try:
                st, txt = self.get_text(endpoint, timeout=5.0)
                if st == 200 and txt.strip().startswith("{"):
                    parsed = json.loads(txt)
                    if isinstance(parsed, dict):
                        if key == "llamacpp_props":
                            info[key] = {
                                k: parsed.get(k)
                                for k in (
                                    "total_slots",
                                    "model_path",
                                    "build_info",
                                    "default_generation_settings",
                                )
                                if k in parsed
                            }
                        elif key == "sglang_server_info":
                            info[key] = {
                                k: parsed.get(k)
                                for k in (
                                    "version",
                                    "model_path",
                                    "speculative_algorithm",
                                    "speculative_num_steps",
                                    "speculative_eagle_topk",
                                    "speculative_num_draft_tokens",
                                    "tp_size",
                                    "context_length",
                                )
                                if k in parsed
                            }
                        else:
                            info[key] = parsed
            except Exception:
                pass
        return detected_model, info

    def stream_chat_completion(
        self,
        *,
        label: str,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        max_tokens: int = 768,
        temperature: float = 0.0,
        top_p: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> RequestMetrics:
        with self._stream_opt_lock:
            include_stream_opts = self.use_stream_options

        res = self._do_stream_request(
            label=label,
            model=model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            include_stream_opts=include_stream_opts,
        )
        # Graceful fallback if server rejects stream_options with HTTP 400
        if (
            not res.ok
            and include_stream_opts
            and res.http_status in (400, 422)
            and res.error
            and "stream_options" in res.error.lower()
        ):
            with self._stream_opt_lock:
                self.use_stream_options = False
            return self._do_stream_request(
                label=label,
                model=model,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                include_stream_opts=False,
            )
        return res

    def _do_stream_request(
        self,
        *,
        label: str,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: Optional[Any],
        max_tokens: int,
        temperature: float,
        top_p: Optional[float],
        seed: Optional[int],
        include_stream_opts: bool,
    ) -> RequestMetrics:
        metrics = RequestMetrics(label=label)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": True,
        }
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if seed is not None:
            payload["seed"] = int(seed)
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        if include_stream_opts:
            payload["stream_options"] = {"include_usage": True}
        if self.extra_body:
            for k, v in self.extra_body.items():
                if isinstance(v, dict) and isinstance(payload.get(k), dict):
                    merged = copy.deepcopy(payload[k])
                    merged.update(copy.deepcopy(v))
                    payload[k] = merged
                else:
                    payload[k] = copy.deepcopy(v)

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = self._build_headers(content_type="application/json")
        headers["Accept"] = "text/event-stream"
        headers["Connection"] = "keep-alive"

        conn, reused_conn = self._get_thread_conn()
        t_start = time.perf_counter()
        wall_deadline = t_start + max(self.timeout * 3.0, 600.0)
        saw_sse_data = False
        t_first_chunk: Optional[float] = None
        t_first_token: Optional[float] = None
        t_first_visible: Optional[float] = None
        t_last_token: Optional[float] = None
        token_timestamps: List[float] = []

        reasoning_parts: List[str] = []
        content_parts: List[str] = []
        tool_calls_acc: Dict[int, Dict[str, Any]] = {}
        usage_obj: Optional[Dict[str, Any]] = None
        timings_obj: Optional[Dict[str, Any]] = None
        resp: Optional[http.client.HTTPResponse] = None
        keep_conn = False

        try:
            for attempt in range(2):
                try:
                    conn.request(
                        "POST",
                        f"{self.api_prefix}/chat/completions",
                        body=body_bytes,
                        headers=headers,
                    )
                    resp = conn.getresponse()
                    break
                except (http.client.HTTPException, OSError) as exc:
                    if attempt == 0 and reused_conn and not isinstance(exc, TimeoutError):
                        self._discard_thread_conn(conn)
                        conn = self._new_conn()
                        reused_conn = False
                        t_start = time.perf_counter()
                        wall_deadline = t_start + max(self.timeout * 3.0, 600.0)
                        continue
                    raise
            assert resp is not None
            metrics.http_status = resp.status
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")[:1000]
                metrics.ok = False
                metrics.error = f"HTTP {resp.status}: {err_body}"
                metrics.e2e_s = round(time.perf_counter() - t_start, 4)
                return metrics

            max_line_bytes = 2 * 1024 * 1024
            saw_done = False
            while True:
                if time.perf_counter() > wall_deadline:
                    metrics.ok = False
                    metrics.error = f"Stream wall-clock timeout exceeded ({wall_deadline - t_start:.0f}s)"
                    break
                raw_line = resp.readline(max_line_bytes)
                if not raw_line:
                    break
                if len(raw_line) >= max_line_bytes and not raw_line.endswith((b"\n", b"\r")):
                    metrics.ok = False
                    metrics.error = f"SSE line exceeded {max_line_bytes} byte cap"
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                saw_sse_data = True
                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    saw_done = True
                    break

                now = time.perf_counter()
                if t_first_chunk is None:
                    t_first_chunk = now

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if not isinstance(chunk, dict):
                    continue
                if "error" in chunk and chunk["error"]:
                    metrics.ok = False
                    metrics.error = f"Stream error: {json.dumps(chunk['error'])[:500]}"
                    break

                metrics.total_chunks += 1
                if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                    usage_obj = chunk["usage"]
                if isinstance(chunk.get("timings"), dict) and chunk["timings"]:
                    timings_obj = chunk["timings"]

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice0 = choices[0]
                if not isinstance(choice0, dict):
                    continue
                if choice0.get("finish_reason"):
                    metrics.finish_reason = str(choice0["finish_reason"])

                delta = choice0.get("delta") or {}
                if not isinstance(delta, dict):
                    continue

                has_reasoning = False
                has_content = False
                has_tool = False

                # Support vLLM/SGLang/llama.cpp reasoning field variants
                r_delta = (
                    delta.get("reasoning_content")
                    if delta.get("reasoning_content") is not None
                    else delta.get("reasoning")
                    if delta.get("reasoning") is not None
                    else delta.get("reasoning_text")
                )
                if isinstance(r_delta, str) and r_delta:
                    reasoning_parts.append(r_delta)
                    metrics.reasoning_chunks += 1
                    has_reasoning = True

                c_delta = delta.get("content")
                if isinstance(c_delta, str) and c_delta:
                    content_parts.append(c_delta)
                    metrics.content_chunks += 1
                    has_content = True

                tc_deltas = delta.get("tool_calls")
                if isinstance(tc_deltas, list) and tc_deltas:
                    for item in tc_deltas:
                        if not isinstance(item, dict):
                            continue
                        raw_idx = item.get("index")
                        idx = int(raw_idx) if raw_idx is not None else 0
                        entry = tool_calls_acc.setdefault(
                            idx,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if item.get("id"):
                            entry["id"] = str(item["id"])
                        if item.get("type"):
                            entry["type"] = str(item["type"])
                        fn = item.get("function")
                        if isinstance(fn, dict):
                            if isinstance(fn.get("name"), str) and fn["name"]:
                                entry["function"]["name"] += fn["name"]
                                has_tool = True
                            if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                                entry["function"]["arguments"] += fn["arguments"]
                                has_tool = True
                    if has_tool:
                        metrics.tool_call_chunks += 1

                if has_reasoning or has_content or has_tool:
                    if t_first_token is None:
                        t_first_token = now
                    if (has_content or has_tool) and t_first_visible is None:
                        t_first_visible = now
                    t_last_token = now
                    token_timestamps.append(now)

            t_end = time.perf_counter()
            if metrics.ok and resp is not None:
                if saw_done and not resp.isclosed():
                    # Drain trailing chunked-encoding terminator so HTTP keep-alive stays clean.
                    try:
                        resp.read()
                    except Exception:
                        pass
                if resp.isclosed() and not resp.will_close:
                    keep_conn = True
        except Exception as exc:
            metrics.ok = False
            metrics.error = f"{type(exc).__name__}: {exc}"
            metrics.e2e_s = round(time.perf_counter() - t_start, 4)
            return metrics
        finally:
            if keep_conn and conn.sock is not None:
                self._tls.conn = conn
            else:
                self._discard_thread_conn(conn)

        # Assemble outputs & run hygiene checks
        if metrics.ok and not saw_sse_data:
            metrics.ok = False
            metrics.error = "non_sse_http_200"
            metrics.e2e_s = round(max(t_end - t_start, 1e-6), 4)
            return metrics

        raw_reasoning = "".join(reasoning_parts)
        raw_content = "".join(content_parts)
        stitched_tools = [tool_calls_acc[i] for i in sorted(tool_calls_acc.keys())]
        reasoning_text, clean_content, reasoning_mode, sep_issues = split_reasoning_and_content(
            raw_reasoning, raw_content
        )
        degen_issues = detect_degeneration(reasoning_text + "\n" + clean_content)
        raw_tool_leak = bool(not stitched_tools and _RAW_TOOL_LEAK_RE.search(raw_content))

        metrics._reasoning_text = reasoning_text
        metrics._content_text = raw_content
        metrics._clean_content = clean_content
        metrics._tool_calls = stitched_tools

        metrics.reasoning_mode = reasoning_mode
        metrics.reasoning_chars = len(reasoning_text)
        metrics.content_chars = len(clean_content)
        metrics.tool_calls_count = len(stitched_tools)
        metrics.tool_call_names = [
            str(tc.get("function", {}).get("name", "")) for tc in stitched_tools
        ]
        metrics.raw_tool_leak = raw_tool_leak
        metrics.hygiene_issues = sep_issues + degen_issues
        if raw_tool_leak:
            metrics.hygiene_issues.append("raw_tool_call_leaked_in_content")

        # Token count extraction (priority: usage -> llama.cpp timings -> streaming chunk count)
        if usage_obj:
            metrics.prompt_tokens = int(usage_obj.get("prompt_tokens") or 0)
            metrics.output_tokens = int(usage_obj.get("completion_tokens") or 0)
            metrics.token_source = "usage"
            ptd = usage_obj.get("prompt_tokens_details")
            if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                metrics.cached_tokens = int(ptd["cached_tokens"])
            ctd = usage_obj.get("completion_tokens_details")
            if isinstance(ctd, dict) and ctd.get("reasoning_tokens") is not None:
                metrics.reasoning_tokens = int(ctd["reasoning_tokens"])

        if timings_obj:
            metrics.server_timings = timings_obj
            if metrics.prompt_tokens == 0:
                metrics.prompt_tokens = int(timings_obj.get("prompt_n") or 0) + int(
                    timings_obj.get("cache_n") or 0
                )
            if metrics.cached_tokens is None and timings_obj.get("cache_n") is not None:
                metrics.cached_tokens = int(timings_obj["cache_n"])
            if metrics.output_tokens == 0 and timings_obj.get("predicted_n") is not None:
                metrics.output_tokens = int(timings_obj["predicted_n"])
                metrics.token_source = "server_timings"

        if metrics.output_tokens == 0 and len(token_timestamps) > 0:
            metrics.output_tokens = len(token_timestamps)
            metrics.token_source = "chunk_count_fallback"

        if metrics.output_tokens == 0 and metrics.ok:
            metrics.hygiene_issues.append("zero_output_tokens")

        # Compute timing metrics
        metrics.e2e_s = round(max(t_end - t_start, 1e-6), 4)
        if t_first_chunk is not None:
            metrics.first_chunk_ms = round((t_first_chunk - t_start) * 1000.0, 2)
        if t_first_token is not None:
            ttft_s = max(t_first_token - t_start, 1e-6)
            metrics.ttft_ms = round(ttft_s * 1000.0, 2)
            if metrics.prompt_tokens > 0:
                metrics.prompt_tps = round(metrics.prompt_tokens / ttft_s, 1)
        if t_first_visible is not None:
            metrics.first_visible_ms = round((t_first_visible - t_start) * 1000.0, 2)

        if t_first_token is not None and metrics.output_tokens > 0:
            if metrics.output_tokens > 1 and t_last_token is not None and t_last_token > t_first_token:
                decode_s = max(t_last_token - t_first_token, 1e-6)
                metrics.decode_s = round(decode_s, 4)
                metrics.decode_tps = round((metrics.output_tokens - 1) / decode_s, 2)
                metrics.tpot_ms = round((decode_s / (metrics.output_tokens - 1)) * 1000.0, 3)
            elif len(token_timestamps) > 1 or metrics.output_tokens == 1:
                decode_s = max(t_end - t_first_token, 1e-6)
                metrics.decode_s = round(decode_s, 4)
                metrics.decode_tps = round(metrics.output_tokens / decode_s, 2)
                metrics.tpot_ms = round((decode_s / metrics.output_tokens) * 1000.0, 3)

        if metrics.output_tokens > 0:
            metrics.e2e_tps = round(metrics.output_tokens / metrics.e2e_s, 2)

        if len(token_timestamps) >= 2:
            itls_ms = [
                (token_timestamps[i] - token_timestamps[i - 1]) * 1000.0
                for i in range(1, len(token_timestamps))
            ]
            metrics.chunk_itl_p50_ms = round(percentile(itls_ms, 50.0) or 0.0, 3)
            metrics.chunk_itl_p95_ms = round(percentile(itls_ms, 95.0) or 0.0, 3)

        return metrics


# ---------------------------------------------------------------------------
# Prometheus /metrics Scraper (vLLM, SGLang, llama.cpp)
# ---------------------------------------------------------------------------


_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]Inf)(?:\s+\d+)?$"
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')
_RELEVANT_METRIC_RE = re.compile(
    r"(spec|mtp|eagle|draft|prefix_cache|cache_hit|kv_cache|gpu_cache|token_usage|preemption|cached_tokens)",
    re.IGNORECASE,
)


def parse_prometheus_text(text: str) -> Dict[str, Any]:
    """Parse Prometheus exposition text into aggregated metric totals, means, and labeled entries."""
    totals: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    labeled: Dict[str, List[Tuple[Dict[str, str], float]]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, label_str, val_str = m.group(1), m.group(2), m.group(3)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if math.isnan(val) or math.isinf(val):
            continue
        totals[name] = totals.get(name, 0.0) + val
        counts[name] = counts.get(name, 0) + 1
        if label_str:
            labels = {lm.group(1): lm.group(2) for lm in _PROM_LABEL_RE.finditer(label_str)}
            labeled.setdefault(name, []).append((labels, val))
    means = {name: totals[name] / counts[name] for name in totals if counts.get(name, 0) > 0}
    return {"totals": totals, "means": means, "labeled": labeled}


def _first_delta(
    before: Dict[str, float], after: Dict[str, float], candidates: Sequence[str]
) -> Optional[float]:
    for name in candidates:
        if name in after:
            return after[name] - before.get(name, 0.0)
    return None


def _first_gauge(after: Dict[str, float], candidates: Sequence[str]) -> Optional[float]:
    for name in candidates:
        if name in after:
            return after[name]
    return None


def diff_prometheus_snapshots(
    before: Optional[Dict[str, Any]],
    after: Optional[Dict[str, Any]],
    request_metrics: Optional[Sequence[RequestMetrics]] = None,
) -> Dict[str, Any]:
    """Compute exact MTP / speculative decoding, prefix cache, and KV usage deltas."""
    out: Dict[str, Any] = {}

    if before and after:
        b_tot: Dict[str, float] = before.get("totals", {})
        a_tot: Dict[str, float] = after.get("totals", {})
        a_means: Dict[str, float] = after.get("means", a_tot)
        b_lab: Dict[str, List[Tuple[Dict[str, str], float]]] = before.get("labeled", {})
        a_lab: Dict[str, List[Tuple[Dict[str, str], float]]] = after.get("labeled", {})

        # Detect engine prefix
        engine = "unknown"
        for k in a_tot:
            if k.startswith("vllm:"):
                engine = "vllm"
                break
            if k.startswith("sglang:"):
                engine = "sglang"
                break
            if k.startswith("llamacpp:"):
                engine = "llamacpp"
                break
        out["engine_metrics_prefix"] = engine

        # 1. Speculative decoding / MTP deltas (vLLM V0/V1 & SGLang)
        drafts_d = _first_delta(
            b_tot,
            a_tot,
            (
                "vllm:spec_decode_num_drafts_total",
                "vllm:spec_decode_num_drafts",
                "sglang:spec_verify_ct_total",
                "sglang:spec_verify_ct",
            ),
        )
        draft_toks_d = _first_delta(
            b_tot,
            a_tot,
            (
                "vllm:spec_decode_num_draft_tokens_total",
                "vllm:spec_decode_num_draft_tokens",
                "sglang:num_spec_tokens_total",
                "sglang:spec_num_draft_tokens_total",
            ),
        )
        acc_toks_d = _first_delta(
            b_tot,
            a_tot,
            (
                "vllm:spec_decode_num_accepted_tokens_total",
                "vllm:spec_decode_num_accepted_tokens",
                "sglang:num_accepted_spec_tokens_total",
                "sglang:spec_num_accepted_tokens_total",
            ),
        )

        if drafts_d is not None and drafts_d > 0:
            out["spec_drafts_delta"] = round(drafts_d, 1)
        if draft_toks_d is not None and draft_toks_d > 0:
            out["spec_draft_tokens_delta"] = round(draft_toks_d, 1)
        if acc_toks_d is not None and acc_toks_d >= 0 and (drafts_d or draft_toks_d):
            out["spec_accepted_tokens_delta"] = round(acc_toks_d, 1)

        if draft_toks_d and draft_toks_d > 0 and acc_toks_d is not None:
            out["mtp_acceptance_rate"] = round(acc_toks_d / draft_toks_d, 4)
        else:
            gauge_rate = _first_gauge(
                a_means,
                (
                    "vllm:spec_decode_draft_acceptance_rate",
                    "sglang:spec_accept_rate",
                ),
            )
            if gauge_rate is not None:
                out["mtp_acceptance_rate"] = round(gauge_rate, 4)

        if drafts_d and drafts_d > 0 and acc_toks_d is not None:
            out["mtp_mean_tokens_per_step"] = round(1.0 + (acc_toks_d / drafts_d), 3)
        else:
            # SGLang histogram sum/count or gauge
            sgl_sum_d = _first_delta(b_tot, a_tot, ("sglang:spec_accept_length_sum",))
            sgl_cnt_d = _first_delta(b_tot, a_tot, ("sglang:spec_accept_length_count",))
            if sgl_sum_d is not None and sgl_cnt_d and sgl_cnt_d > 0:
                out["mtp_mean_tokens_per_step"] = round(sgl_sum_d / sgl_cnt_d, 3)
            else:
                gauge_len = _first_gauge(
                    a_means,
                    (
                        "sglang:spec_accept_length",
                        "vllm:spec_decode_mean_acceptance_length",
                    ),
                )
                if gauge_len is not None and gauge_len > 0:
                    out["mtp_mean_tokens_per_step"] = round(gauge_len, 3)

        # Per-position acceptance rates (vLLM V1)
        for pos_metric in (
            "vllm:spec_decode_num_accepted_tokens_per_pos_total",
            "vllm:spec_decode_num_accepted_tokens_per_pos",
        ):
            if pos_metric in a_lab and drafts_d and drafts_d > 0:
                b_pos: Dict[str, float] = {}
                for lbl, val in b_lab.get(pos_metric, []):
                    p = lbl.get("position")
                    if p is not None:
                        b_pos[p] = b_pos.get(p, 0.0) + val
                a_pos: Dict[str, float] = {}
                for lbl, val in a_lab.get(pos_metric, []):
                    p = lbl.get("position")
                    if p is not None:
                        a_pos[p] = a_pos.get(p, 0.0) + val
                per_pos = {
                    p: round((a_pos[p] - b_pos.get(p, 0.0)) / drafts_d, 4)
                    for p in sorted(a_pos.keys(), key=lambda x: int(x) if x.isdigit() else x)
                }
                if per_pos:
                    out["mtp_acceptance_per_pos"] = per_pos
                break

        # 2. Prefix cache hit rate
        pc_hits_d = _first_delta(
            b_tot,
            a_tot,
            (
                "vllm:prefix_cache_hits_total",
                "vllm:prefix_cache_hits",
                "vllm:gpu_prefix_cache_hits_total",
                "vllm:gpu_prefix_cache_hits",
                "sglang:cached_tokens_total",
            ),
        )
        pc_queries_d = _first_delta(
            b_tot,
            a_tot,
            (
                "vllm:prefix_cache_queries_total",
                "vllm:prefix_cache_queries",
                "vllm:gpu_prefix_cache_queries_total",
                "vllm:gpu_prefix_cache_queries",
                "sglang:prompt_tokens_total",
            ),
        )
        if pc_queries_d and pc_queries_d > 0 and pc_hits_d is not None:
            out["prefix_cache_hit_rate"] = round(pc_hits_d / pc_queries_d, 4)
            out["prefix_cache_hits_delta"] = round(pc_hits_d, 1)
            out["prefix_cache_queries_delta"] = round(pc_queries_d, 1)
        else:
            sgl_hit_rate = _first_gauge(a_means, ("sglang:cache_hit_rate",))
            if sgl_hit_rate is not None:
                out["prefix_cache_hit_rate"] = round(sgl_hit_rate, 4)

        # 3. KV cache utilization snapshot
        kv_usage = _first_gauge(
            a_means,
            (
                "vllm:kv_cache_usage_perc",
                "vllm:gpu_cache_usage_perc",
                "sglang:token_usage",
                "llamacpp:kv_cache_usage_ratio",
            ),
        )
        if kv_usage is not None:
            # Normalize to percentage (0-100) if ratio <= 1.0
            out["kv_cache_usage_pct"] = round(kv_usage * 100.0 if kv_usage <= 1.0 else kv_usage, 2)

        # 4. Catch-all relevant deltas/gauges for newer late-2026 metrics
        relevant_deltas: Dict[str, float] = {}
        for k, a_val in a_tot.items():
            if _RELEVANT_METRIC_RE.search(k):
                d = a_val - b_tot.get(k, 0.0)
                if abs(d) > 1e-9:
                    relevant_deltas[k] = round(d, 4)
        if relevant_deltas:
            out["raw_relevant_deltas"] = relevant_deltas

    # Fallback/augmentation from per-request llama.cpp timings or OpenAI cached_tokens
    if request_metrics:
        draft_n_sum = 0
        draft_acc_sum = 0
        cache_n_sum = 0
        prompt_sum = 0
        for rm in request_metrics:
            if not rm.ok:
                continue
            if rm.prompt_tokens > 0 and rm.cached_tokens is not None:
                cache_n_sum += rm.cached_tokens
                prompt_sum += rm.prompt_tokens
            t = rm.server_timings
            if isinstance(t, dict):
                draft_n_sum += int(t.get("draft_n") or 0)
                draft_acc_sum += int(t.get("draft_n_accepted") or 0)
        if draft_n_sum > 0 and "mtp_acceptance_rate" not in out:
            out["mtp_acceptance_rate"] = round(draft_acc_sum / draft_n_sum, 4)
            out["spec_draft_tokens_delta"] = draft_n_sum
            out["spec_accepted_tokens_delta"] = draft_acc_sum
            out["mtp_source"] = "server_timings"
        if prompt_sum > 0 and "prefix_cache_hit_rate" not in out:
            out["prefix_cache_hit_rate"] = round(cache_n_sum / prompt_sum, 4)
            out["prefix_cache_source"] = "response_usage_or_timings"

    return out


class MetricsScraper:
    def __init__(self, client: OpenAIClient, metrics_url: Optional[str], enabled: bool = True) -> None:
        self.client = client
        self.url = metrics_url or client.default_metrics_url()
        self.enabled = enabled
        self.available: Optional[bool] = None

    def scrape(self) -> Optional[Dict[str, Any]]:
        if not self.enabled or self.available is False:
            return None
        try:
            status, body = self.client.get_text(self.url, timeout=5.0)
            if status == 200 and body:
                self.available = True
                return parse_prometheus_text(body)
            if self.available is None:
                self.available = False
        except Exception:
            if self.available is None:
                self.available = False
        return None


# ---------------------------------------------------------------------------
# Tokenizer Calibration & Warmup
# ---------------------------------------------------------------------------


def calibrate_tokenizer(
    client: OpenAIClient,
    model: str,
    generator: SyntheticRepoGenerator,
    salt: str,
) -> Dict[str, Any]:
    """Measure exact chars/token ratio on synthetic code via a tiny 1-token probe."""
    sample_text, _ = generator.build_repo_bundle(
        target_tokens=1200, salt=f"{salt}-cal", seed=7, header_label="Calibration Sample"
    )
    probe_messages = [
        {"role": "system", "content": "Reply with OK."},
        {"role": "user", "content": sample_text + "\nReply with OK."},
    ]
    res = client.stream_chat_completion(
        label="tokenizer_calibration",
        model=model,
        messages=probe_messages,
        tools=None,
        max_tokens=1,
        temperature=0.0,
    )
    if res.ok and res.prompt_tokens > 200:
        # Subtract ~25 tokens of chat template/system overhead
        effective_tokens = max(100, res.prompt_tokens - 25)
        cpt = round(len(sample_text) / effective_tokens, 3)
        if 2.0 <= cpt <= 6.0:
            generator.chars_per_token = cpt
        return {
            "calibrated": True,
            "sample_chars": len(sample_text),
            "measured_prompt_tokens": res.prompt_tokens,
            "chars_per_token": generator.chars_per_token,
        }
    return {
        "calibrated": False,
        "chars_per_token": generator.chars_per_token,
        "note": res.error or "usage.prompt_tokens unavailable; using default chars_per_token",
    }


def run_warmup(client: OpenAIClient, model: str, count: int, temperature: float, top_p: Optional[float]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for i in range(max(0, count)):
        res = client.stream_chat_completion(
            label=f"warmup_{i + 1}",
            model=model,
            messages=[
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": "Briefly explain what `git_status` does in one sentence."},
            ],
            tools=AGENT_TOOLS,
            max_tokens=64,
            temperature=temperature,
            top_p=top_p,
        )
        records.append(
            {
                "ok": res.ok,
                "ttft_ms": res.ttft_ms,
                "decode_tps": res.decode_tps,
                "output_tokens": res.output_tokens,
                "error": res.error,
            }
        )
    return records


# ---------------------------------------------------------------------------
# Scenario 1: Single-Turn Cold & Warm Prefix Cache TTFT + Decode TPS
# ---------------------------------------------------------------------------


_WARM_SUFFIXES = [
    "\n\n---\nTask B (Warm Follow-up 1): Identify the top 2 concurrency or locking risks in the files above and cite exact module paths and method names in a concise bullet list.",
    "\n\n---\nTask C (Warm Follow-up 2): List 3 concrete unit tests you would add for backpressure, expiration pruning, and stale-generation fencing in the snapshot above.",
    "\n\n---\nTask D (Warm Follow-up 3): Summarize which configuration thresholds (watermarks, timeouts, max_inflight) could interact poorly under traffic bursts.",
]


def run_prefix_scenario(
    *,
    client: OpenAIClient,
    scraper: MetricsScraper,
    generator: SyntheticRepoGenerator,
    model: str,
    context_lengths: List[int],
    warm_runs: int,
    max_tokens: int,
    temperature: float,
    top_p: Optional[float],
    seed: int,
    run_salt: str,
    log_fn,
) -> Dict[str, Any]:
    log_fn(f"[Scenario 1: prefix] lengths={context_lengths}, warm_runs={warm_runs}, max_tokens={max_tokens}")
    # Account for system prompt + 10 tool schemas (~1100 tokens)
    tool_overhead_tokens = 1100
    entries: List[Dict[str, Any]] = []

    for target_len in context_lengths:
        len_salt = f"{run_salt}-pfx-{target_len}-{uuid.uuid4().hex[:6]}"
        repo_target = max(600, target_len - tool_overhead_tokens)
        repo_bundle, repo_files = generator.build_repo_bundle(
            target_tokens=repo_target,
            salt=len_salt,
            seed=seed + target_len,
            header_label=f"Prefix Benchmark Snapshot ({target_len} tok)",
        )
        # Place the shared repository snapshot in its own prefix turn so engines that
        # checkpoint hybrid recurrent/KV state on message boundaries (e.g. Basalt Qwen4,
        # vLLM APC, SGLang RadixAttention, llama.cpp) can reuse the entire shared prefix.
        shared_prefix_messages = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": repo_bundle},
            {
                "role": "assistant",
                "content": "I have reviewed the repository snapshot and am ready for your analysis tasks.",
            },
        ]
        cold_messages = shared_prefix_messages + [
            {
                "role": "user",
                "content": (
                    "Task A (Cold Analysis): Review the modules above. Summarize the overall architecture "
                    "and highlight the top 3 reliability or fencing invariants enforced across these services. Be concise."
                ),
            }
        ]

        m_before = scraper.scrape()
        cold_res = client.stream_chat_completion(
            label=f"prefix_{target_len}_cold",
            model=model,
            messages=cold_messages,
            tools=AGENT_TOOLS,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        log_fn(
            f"  len~{target_len:>5d} COLD: ok={cold_res.ok} prompt={cold_res.prompt_tokens} "
            f"out={cold_res.output_tokens} ttft={fmt_num(cold_res.ttft_ms)}ms "
            f"decode={fmt_num(cold_res.decode_tps)} tok/s"
        )

        warm_results: List[RequestMetrics] = []
        if not cold_res.ok:
            log_fn(f"  len~{target_len:>5d} skipping warm runs because cold request failed: {cold_res.error}")
        else:
            for w_idx in range(max(0, warm_runs)):
                suffix = _WARM_SUFFIXES[w_idx % len(_WARM_SUFFIXES)]
                if w_idx >= len(_WARM_SUFFIXES):
                    suffix = f"{suffix} (pass {w_idx + 1})"
                warm_messages = shared_prefix_messages + [
                    {"role": "user", "content": suffix.lstrip("\n -")}
                ]
                w_res = client.stream_chat_completion(
                    label=f"prefix_{target_len}_warm_{w_idx + 1}",
                    model=model,
                    messages=warm_messages,
                    tools=AGENT_TOOLS,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed + w_idx + 1,
                )
                warm_results.append(w_res)
                log_fn(
                    f"  len~{target_len:>5d} WARM#{w_idx + 1}: ok={w_res.ok} prompt={w_res.prompt_tokens} "
                    f"cached={w_res.cached_tokens} out={w_res.output_tokens} "
                    f"ttft={fmt_num(w_res.ttft_ms)}ms decode={fmt_num(w_res.decode_tps)} tok/s"
                )
        m_after = scraper.scrape()

        ok_warms = [w for w in warm_results if w.ok]
        warm_ttfts = [w.ttft_ms for w in ok_warms if w.ttft_ms is not None]
        warm_tps = [w.decode_tps for w in ok_warms if w.decode_tps is not None]
        warm_tpots = [w.tpot_ms for w in ok_warms if w.tpot_ms is not None]
        warm_cached = [
            (w.cached_tokens / w.prompt_tokens)
            for w in ok_warms
            if w.cached_tokens is not None and w.prompt_tokens > 0
        ]

        warm_ttft_p50 = percentile(warm_ttfts, 50.0)
        cache_speedup = (
            round(cold_res.ttft_ms / warm_ttft_p50, 2)
            if (cold_res.ok and cold_res.ttft_ms and warm_ttft_p50 and warm_ttft_p50 > 0)
            else None
        )

        entries.append(
            {
                "target_tokens": target_len,
                "repo_files_count": len(repo_files),
                "cold": cold_res.to_dict(),
                "warm_runs": [w.to_dict() for w in warm_results],
                "summary": {
                    "actual_prompt_tokens": cold_res.prompt_tokens,
                    "cold_ttft_ms": cold_res.ttft_ms,
                    "warm_ttft_p50_ms": round(warm_ttft_p50, 2) if warm_ttft_p50 is not None else None,
                    "warm_ttft_mean_ms": summarize_numbers(warm_ttfts)["mean"],
                    "cache_speedup_x": cache_speedup,
                    "warm_cached_ratio": round(statistics.fmean(warm_cached), 4) if warm_cached else None,
                    "cold_decode_tps": cold_res.decode_tps,
                    "warm_decode_tps_p50": summarize_numbers(warm_tps)["p50"],
                    "warm_tpot_p50_ms": summarize_numbers(warm_tpots)["p50"],
                    "cold_e2e_s": cold_res.e2e_s,
                    "warm_e2e_p50_s": summarize_numbers([w.e2e_s for w in ok_warms])["p50"],
                    "hygiene_issue_count": len(cold_res.hygiene_issues)
                    + sum(len(w.hygiene_issues) for w in warm_results),
                },
                "engine_metrics": diff_prometheus_snapshots(
                    m_before, m_after, [cold_res] + warm_results
                ),
            }
        )

    return {"context_lengths": context_lengths, "entries": entries}


# ---------------------------------------------------------------------------
# Scenario 2: Realistic Multi-Turn Agent Trajectory Replay
# ---------------------------------------------------------------------------


_TRAJECTORY_BUGGY_LEASE_CODE = '''"""Distributed lease manager with monotonic expiry and fencing tokens."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Dict, Optional


@dataclass
class LeaseEntry:
    resource_id: str
    holder_id: str
    fence_token: int
    expires_at_monotonic: float
    renew_count: int = 0


class LeaseManager:
    def __init__(self, default_ttl_sec: float = 30.0) -> None:
        self.default_ttl_sec = default_ttl_sec
        self._lock = threading.RLock()
        self._leases: Dict[str, LeaseEntry] = {}
        self._next_fence: int = 1

    def acquire(self, resource_id: str, holder_id: str, ttl_sec: Optional[float] = None) -> Optional[LeaseEntry]:
        now = time.monotonic()
        ttl = self.default_ttl_sec if ttl_sec is None else ttl_sec
        with self._lock:
            existing = self._leases.get(resource_id)
            if existing is not None and existing.expires_at_monotonic > now and existing.holder_id != holder_id:
                return None
            fence = self._next_fence
            self._next_fence += 1
            entry = LeaseEntry(
                resource_id=resource_id,
                holder_id=holder_id,
                fence_token=fence,
                expires_at_monotonic=now + ttl,
            )
            self._leases[resource_id] = entry
            return entry

    def renew(self, resource_id: str, holder_id: str, ttl_sec: Optional[float] = None) -> bool:
        # BUG: compares monotonic expiry against wall-clock time.time() and forgets to update expires_at_monotonic
        now_wall = time.time()
        with self._lock:
            existing = self._leases.get(resource_id)
            if existing is None or existing.holder_id != holder_id:
                return False
            if existing.expires_at_monotonic <= now_wall:
                return False
            existing.renew_count += 1
            return True

    def validate_fence(self, resource_id: str, holder_id: str, fence_token: int) -> bool:
        now = time.monotonic()
        with self._lock:
            existing = self._leases.get(resource_id)
            if existing is None:
                return False
            return (
                existing.holder_id == holder_id
                and existing.fence_token == fence_token
                and existing.expires_at_monotonic > now
            )
'''


def _safe_tool_call_history_entry(tc: Dict[str, Any], turn_idx: int, call_idx: int) -> Dict[str, Any]:
    tc_id = tc.get("id") or f"call_t{turn_idx}_{call_idx}"
    fn = tc.get("function") or {}
    name = str(fn.get("name") or "read_file")
    args_str = str(fn.get("arguments") or "{}")
    try:
        json.loads(args_str)
    except Exception:
        args_str = "{}"
    return {
        "id": tc_id,
        "type": "function",
        "function": {"name": name, "arguments": args_str},
    }


def _build_trajectory_step_payload(
    step_idx: int,
    generator: SyntheticRepoGenerator,
    salt: str,
    seed: int,
) -> Tuple[str, str]:
    """
    Return (tool_output_text, next_user_nudge_if_no_tool_call) for turn step_idx (0-based).
    Each step appends realistic ~2K-4K tokens of repository/test context to grow the prefix naturally.
    """
    if step_idx == 0:
        extra, _ = generator.build_repo_bundle(
            target_tokens=2200, salt=f"{salt}-trj-s0", seed=seed + 11, header_label="Grep & Tree Context"
        )
        tool_out = (
            "Matches for `LeaseManager` / `renew`:\n"
            "  services/scheduler/lease_manager.py:18: class LeaseManager:\n"
            "  services/scheduler/lease_manager.py:45: def renew(self, resource_id: str, holder_id: str, ttl_sec: Optional[float] = None) -> bool:\n"
            "  services/scheduler/worker_loop.py:84: ok = self.leases.renew(shard_id, self.worker_id, ttl_sec=self.heartbeat_ttl)\n"
            "  tests/test_lease_manager.py:61: def test_renew_extends_deadline_and_survives_ttl():\n\n"
            + extra
            + "\nNext: inspect `services/scheduler/lease_manager.py` using `read_file`."
        )
        return tool_out, "Here are the search matches. Please call `read_file` on `services/scheduler/lease_manager.py` next."

    if step_idx == 1:
        extra, _ = generator.build_repo_bundle(
            target_tokens=3200, salt=f"{salt}-trj-s1", seed=seed + 22, header_label="Related Scheduler Modules"
        )
        numbered = "\n".join(
            f"{i:03d}: {ln}" for i, ln in enumerate(_TRAJECTORY_BUGGY_LEASE_CODE.splitlines(), start=1)
        )
        tool_out = (
            f"=== FILE: services/scheduler/lease_manager.py ===\n{numbered}\n=== END FILE ===\n\n"
            f"Adjacent module context:\n{extra}\n"
            "Next: inspect `tests/test_lease_manager.py` using `read_file`."
        )
        return tool_out, "Please inspect `tests/test_lease_manager.py` with `read_file` to check expected renewal semantics."

    if step_idx == 2:
        extra, _ = generator.build_repo_bundle(
            target_tokens=3200, salt=f"{salt}-trj-s2", seed=seed + 33, header_label="Caller & Integration Tests"
        )
        test_code = '''# tests/test_lease_manager.py
import time
from services.scheduler.lease_manager import LeaseManager

def test_renew_extends_deadline_and_survives_ttl(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    mgr = LeaseManager(default_ttl_sec=10.0)
    lease = mgr.acquire("shard-7", "worker-a")
    assert lease is not None
    clock[0] = 1006.0
    assert mgr.renew("shard-7", "worker-a", ttl_sec=10.0) is True
    clock[0] = 1012.0
    assert mgr.validate_fence("shard-7", "worker-a", lease.fence_token) is True
    assert mgr.acquire("shard-7", "worker-b") is None
'''
        tool_out = (
            f"=== FILE: tests/test_lease_manager.py ===\n{test_code}\n=== END FILE ===\n\n"
            f"{extra}\n"
            "Next: run `pytest tests/test_lease_manager.py -vv` via `run_command` to reproduce the failure."
        )
        return tool_out, "Now call `run_command` to execute `pytest tests/test_lease_manager.py -vv`."

    if step_idx == 3:
        extra, _ = generator.build_repo_bundle(
            target_tokens=2000, salt=f"{salt}-trj-s3", seed=seed + 44, header_label="Captured Debug Trace"
        )
        tool_out = (
            "Exit code: 1\n"
            "FAILED tests/test_lease_manager.py::test_renew_extends_deadline_and_survives_ttl\n"
            "E   assert False is True\n"
            "E    +  where False = <LeaseManager>.renew('shard-7', 'worker-a', ttl_sec=10.0)\n"
            "Diagnostics: time.time() returned 1765148200.4 while expires_at_monotonic was 1010.0.\n"
            "Additionally, renew() never extended expires_at_monotonic using now + ttl.\n\n"
            f"{extra}\n"
            "Next: call `edit_file` to fix `LeaseManager.renew` in `services/scheduler/lease_manager.py`."
        )
        return tool_out, "Reproduced! Now call `edit_file` on `services/scheduler/lease_manager.py` to fix `renew()`."

    if step_idx == 4:
        extra, _ = generator.build_repo_bundle(
            target_tokens=1800, salt=f"{salt}-trj-s4", seed=seed + 55, header_label="Static Analysis & Diff"
        )
        tool_out = (
            "Edit applied cleanly to `services/scheduler/lease_manager.py`.\n"
            "Static check note: verify `ttl = self.default_ttl_sec if ttl_sec is None else ttl_sec` "
            "and check `git_diff` or re-run `pytest tests/test_lease_manager.py -vv` via `run_command`.\n\n"
            f"{extra}"
        )
        return tool_out, "Edit applied. Please call `run_command` to re-run `pytest tests/test_lease_manager.py -vv`."

    if step_idx == 5:
        extra, _ = generator.build_repo_bundle(
            target_tokens=2000, salt=f"{salt}-trj-s5", seed=seed + 66, header_label="Full Test Suite Output"
        )
        tool_out = (
            "Exit code: 0\n"
            "tests/test_lease_manager.py::test_acquire_exclusive PASSED [ 25%]\n"
            "tests/test_lease_manager.py::test_renew_extends_deadline_and_survives_ttl PASSED [ 50%]\n"
            "tests/test_lease_manager.py::test_stale_fence_rejected PASSED [ 75%]\n"
            "tests/test_lease_manager.py::test_reacquire_after_expiry PASSED [100%]\n"
            "4 passed in 0.19s\n\n"
            f"{extra}\n"
            "All tests pass. Provide your final concise engineering summary (no further tool calls needed)."
        )
        return tool_out, "All 4 tests passed! Provide a concise final root-cause and fix summary without calling tools."

    return (
        "Command completed with exit code 0. Provide your final concise root-cause and fix summary.",
        "Please provide the final concise summary of the root cause and fix.",
    )


def _build_assistant_history_message(
    res: RequestMetrics,
    turn_idx: int,
    preserve_reasoning: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Build OpenAI assistant history message for multi-turn continuation.
    Handles both structured `reasoning_content` (vLLM/SGLang/llama.cpp) and inline `<think>`
    when `preserve_reasoning=True`, and safely sanitizes tool_calls.
    """
    safe_tcs = [
        _safe_tool_call_history_entry(tc, turn_idx, idx)
        for idx, tc in enumerate(res._tool_calls)
    ]
    if preserve_reasoning:
        if res.reasoning_mode == "structured_field" and res._reasoning_text:
            content_val = res._clean_content or ("" if safe_tcs else "(no output)")
            msg: Dict[str, Any] = {
                "role": "assistant",
                "reasoning_content": res._reasoning_text,
                "content": content_val,
            }
        elif res.reasoning_mode == "inline_think_tags" and res._content_text:
            msg = {
                "role": "assistant",
                "content": res._content_text,
            }
        else:
            msg = {
                "role": "assistant",
                "content": res._clean_content or ("" if safe_tcs else "(no output)"),
            }
    else:
        msg = {
            "role": "assistant",
            "content": res._clean_content or ("" if safe_tcs else "(no output)"),
        }
    if safe_tcs:
        msg["tool_calls"] = safe_tcs
    return msg, safe_tcs


def _validate_extra_body_for_qwen4(extra_body: Dict[str, Any]) -> Optional[str]:
    """Reject known invalid Qwen4 reasoning_effort='medium' (valid: off/none/low/high/xhigh)."""
    candidates: List[Tuple[str, Any]] = []
    if "reasoning_effort" in extra_body:
        candidates.append(("reasoning_effort", extra_body["reasoning_effort"]))
    ctk = extra_body.get("chat_template_kwargs")
    if isinstance(ctk, dict) and "reasoning_effort" in ctk:
        candidates.append(("chat_template_kwargs.reasoning_effort", ctk["reasoning_effort"]))
    for field_name, val in candidates:
        if isinstance(val, str) and val.strip().lower() == "medium":
            return (
                f"Invalid Qwen4 {field_name}='medium': Qwen4 only supports "
                "'off'/'none', 'low', 'high', or 'xhigh' (never 'medium')."
            )
    return None


def _should_preserve_history_reasoning(mode: str, extra_body: Dict[str, Any]) -> bool:
    if mode == "preserve":
        return True
    if mode == "strip":
        return False
    # mode == "auto": follow chat_template_kwargs.preserve_thinking if set
    ctk = extra_body.get("chat_template_kwargs")
    if isinstance(ctk, dict) and ctk.get("preserve_thinking"):
        return True
    return bool(extra_body.get("preserve_thinking"))


def run_trajectory_scenario(
    *,
    client: OpenAIClient,
    scraper: MetricsScraper,
    generator: SyntheticRepoGenerator,
    model: str,
    num_turns: int,
    base_tokens: int,
    max_tokens: int,
    temperature: float,
    top_p: Optional[float],
    seed: int,
    run_salt: str,
    preserve_history_reasoning: bool,
    log_fn,
) -> Dict[str, Any]:
    num_turns = max(3, min(10, int(num_turns)))
    trj_salt = f"{run_salt}-trj-{uuid.uuid4().hex[:6]}"
    log_fn(
        f"[Scenario 2: trajectory] turns={num_turns}, base_tokens={base_tokens}, "
        f"max_tokens={max_tokens}, preserve_history_reasoning={preserve_history_reasoning}"
    )

    base_repo, _ = generator.build_repo_bundle(
        target_tokens=max(1200, base_tokens - 1100),
        salt=trj_salt,
        seed=seed + 500,
        header_label="Active Repository Context (Incident INC-4821)",
    )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{base_repo}\n\n"
                "## Bug Ticket INC-4821\n"
                "Workers lose active shard leases immediately on their first heartbeat renewal, "
                "causing duplicate shard assignments. Start by calling `grep_search` to locate "
                "`LeaseManager` and its `renew` method."
            ),
        },
    ]

    m_before = scraper.scrape()
    t_wall_start = time.perf_counter()
    turn_metrics: List[RequestMetrics] = []
    turn_records: List[Dict[str, Any]] = []
    prev_prompt_tokens = 0

    for turn_idx in range(num_turns):
        is_final = turn_idx == (num_turns - 1)
        res = client.stream_chat_completion(
            label=f"trajectory_turn_{turn_idx + 1}",
            model=model,
            messages=messages,
            tools=AGENT_TOOLS,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed + turn_idx,
        )
        turn_metrics.append(res)
        delta_prompt = max(0, res.prompt_tokens - prev_prompt_tokens) if prev_prompt_tokens else res.prompt_tokens
        prev_prompt_tokens = res.prompt_tokens or prev_prompt_tokens

        turn_rec = res.to_dict()
        turn_rec["turn"] = turn_idx + 1
        turn_rec["new_prompt_tokens_delta"] = delta_prompt
        turn_records.append(turn_rec)

        log_fn(
            f"  turn {turn_idx + 1}/{num_turns}: ok={res.ok} prompt={res.prompt_tokens} "
            f"(+{delta_prompt}) cached={res.cached_tokens} out={res.output_tokens} "
            f"ttft={fmt_num(res.ttft_ms)}ms decode={fmt_num(res.decode_tps)} tok/s "
            f"tools={res.tool_call_names}"
        )

        if not res.ok or is_final:
            if not res.ok:
                break
            continue

        # Append assistant turn and deterministic tool response / follow-up
        step_tool_out, step_user_nudge = _build_trajectory_step_payload(
            turn_idx, generator, trj_salt, seed
        )
        asst_msg, safe_tcs = _build_assistant_history_message(
            res, turn_idx + 1, preserve_history_reasoning
        )
        messages.append(asst_msg)
        if safe_tcs:
            for idx, tc in enumerate(safe_tcs):
                t_content = (
                    step_tool_out
                    if idx == 0
                    else f"Tool `{tc['function']['name']}` completed cleanly (no additional issues found)."
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "content": t_content,
                    }
                )
        else:
            messages.append(
                {
                    "role": "user",
                    "content": f"{step_tool_out}\n\n{step_user_nudge}",
                }
            )

    total_wall_s = round(time.perf_counter() - t_wall_start, 3)
    m_after = scraper.scrape()

    ok_turns = [r for r in turn_metrics if r.ok]
    ttfts = [r.ttft_ms for r in ok_turns if r.ttft_ms is not None]
    warm_ttfts = [r.ttft_ms for r in ok_turns[1:] if r.ttft_ms is not None]
    decode_tpss = [r.decode_tps for r in ok_turns if r.decode_tps is not None]
    total_out_toks = sum(r.output_tokens for r in ok_turns)
    total_decode_s = sum(r.decode_s or 0.0 for r in ok_turns)
    total_ttft_s = sum((r.ttft_ms or 0.0) / 1000.0 for r in ok_turns)

    return {
        "turns_requested": num_turns,
        "turns_completed": len(ok_turns),
        "turns": turn_records,
        "summary": {
            "total_wall_clock_s": total_wall_s,
            "total_ttft_s": round(total_ttft_s, 3),
            "total_decode_s": round(total_decode_s, 3),
            "total_output_tokens": total_out_toks,
            "min_prompt_tokens": min((r.prompt_tokens for r in ok_turns), default=0),
            "max_prompt_tokens": max((r.prompt_tokens for r in ok_turns), default=0),
            "avg_ttft_ms": summarize_numbers(ttfts)["mean"],
            "p95_ttft_ms": summarize_numbers(ttfts)["p95"],
            "warm_turns_avg_ttft_ms": summarize_numbers(warm_ttfts)["mean"],
            "overall_decode_tps": round(total_out_toks / max(total_decode_s, 1e-6), 2)
            if total_out_toks > 0
            else None,
            "turn_decode_tps_p50": summarize_numbers(decode_tpss)["p50"],
            "tool_call_turns": sum(1 for r in ok_turns if r.tool_calls_count > 0),
            "hygiene_issue_count": sum(len(r.hygiene_issues) for r in turn_metrics),
        },
        "engine_metrics": diff_prometheus_snapshots(m_before, m_after, turn_metrics),
    }


# ---------------------------------------------------------------------------
# Scenario 3: Concurrent Agent Burst Workload (C = 1, 2, 4, 8)
# ---------------------------------------------------------------------------


def run_burst_scenario(
    *,
    client: OpenAIClient,
    scraper: MetricsScraper,
    generator: SyntheticRepoGenerator,
    model: str,
    concurrencies: List[int],
    context_tokens: int,
    turns_per_session: int,
    shared_prefix_ratio: float,
    max_tokens: int,
    temperature: float,
    top_p: Optional[float],
    seed: int,
    run_salt: str,
    preserve_history_reasoning: bool,
    log_fn,
) -> Dict[str, Any]:
    shared_ratio = max(0.0, min(0.95, float(shared_prefix_ratio)))
    turns_per_session = max(1, int(turns_per_session))
    log_fn(
        f"[Scenario 3: burst] concurrencies={concurrencies}, ctx~{context_tokens}, "
        f"turns/session={turns_per_session}, shared_prefix={shared_ratio:.0%}, "
        f"preserve_history_reasoning={preserve_history_reasoning}"
    )

    levels: List[Dict[str, Any]] = []
    tool_overhead = 1100
    prior_level_canaries: List[str] = []

    for conc in concurrencies:
        conc_salt = f"{run_salt}-burst-c{conc}-{uuid.uuid4().hex[:6]}"
        effective_ctx = max(1200, context_tokens - tool_overhead)
        shared_toks = int(effective_ctx * shared_ratio)
        unique_toks = max(400, effective_ctx - shared_toks)

        shared_repo = ""
        if shared_toks >= 400:
            shared_repo, _ = generator.build_repo_bundle(
                target_tokens=shared_toks,
                salt=f"{conc_salt}-shared",
                seed=seed + conc * 100,
                header_label=f"Shared Monorepo Prefix (C={conc})",
            )

        # Pre-generate all per-session inputs + unique isolation canaries BEFORE timers start
        session_canaries: List[str] = [
            f"CANARY-C{conc}-S{s_idx + 1:02d}-{uuid.uuid4().hex[:6].upper()}"
            for s_idx in range(conc)
        ]
        session_payloads: List[Tuple[str, str, str]] = []
        for s_idx in range(conc):
            canary = session_canaries[s_idx]
            uniq_repo, _ = generator.build_repo_bundle(
                target_tokens=unique_toks,
                salt=f"{conc_salt}-s{s_idx}",
                seed=seed + conc * 100 + s_idx + 1,
                header_label=f"Subagent-{s_idx + 1} Module Slice ({canary})",
            )
            followup_ctx, _ = generator.build_repo_bundle(
                target_tokens=1500,
                salt=f"{conc_salt}-s{s_idx}-t2",
                seed=seed + conc * 200 + s_idx + 1,
                header_label=f"Subagent-{s_idx + 1} Tool Output ({canary})",
            )
            session_payloads.append((canary, uniq_repo, followup_ctx))

        barrier = threading.Barrier(conc)
        m_before = scraper.scrape()

        def worker(
            s_idx: int,
            _payloads: List[Tuple[str, str, str]] = session_payloads,
            _shared: str = shared_repo,
            _barrier: threading.Barrier = barrier,
            _conc: int = conc,
        ) -> Tuple[int, List[RequestMetrics], float, float]:
            canary, uniq_repo, followup_ctx = _payloads[s_idx]
            final_turn_inst = (
                f"Start your final response with `[SESSION:{canary}]` verbatim, then provide "
                "a concise 3-bullet patch recommendation without calling tools."
            )
            turn1_prompt = (
                f"{_shared}\n{uniq_repo}\n\n"
                f"Session Marker: `{canary}`\n"
                f"Subagent task #{s_idx + 1}: Inspect the assigned modules above. "
                + (
                    final_turn_inst
                    if turns_per_session == 1
                    else (
                        "Call `grep_search` or `read_file` for the most critical fencing/timeout path, "
                        f"or concisely summarize the top risk prefixed with `[SESSION:{canary}]`."
                    )
                )
            )
            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": turn1_prompt},
            ]
            _barrier.wait(timeout=30.0)
            t0 = time.perf_counter()
            sess_metrics: List[RequestMetrics] = []
            for t_idx in range(turns_per_session):
                res = client.stream_chat_completion(
                    label=f"burst_c{_conc}_s{s_idx + 1}_t{t_idx + 1}",
                    model=model,
                    messages=messages,
                    tools=AGENT_TOOLS,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed + s_idx * 10 + t_idx,
                )
                sess_metrics.append(res)
                if not res.ok or t_idx == (turns_per_session - 1):
                    break
                asst_msg, safe_tcs = _build_assistant_history_message(
                    res, t_idx + 1, preserve_history_reasoning
                )
                messages.append(asst_msg)
                is_next_final = (t_idx + 1) == (turns_per_session - 1)
                followup_inst = (
                    final_turn_inst
                    if is_next_final
                    else f"Continue analysis for `{canary}` with one targeted tool call or concise note."
                )
                if safe_tcs:
                    for ci, tc in enumerate(safe_tcs):
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": tc["function"]["name"],
                                "content": (
                                    f"{followup_ctx}\n{followup_inst}" if ci == 0 else "OK."
                                ),
                            }
                        )
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Additional context ({canary}):\n{followup_ctx}\n\n{followup_inst}",
                        }
                    )
            t1 = time.perf_counter()
            return s_idx, sess_metrics, t0, t1

        all_reqs: List[RequestMetrics] = []
        session_results: List[Tuple[int, List[RequestMetrics]]] = []
        start_times: List[float] = []
        end_times: List[float] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(worker, i) for i in range(conc)]
            for s_idx_fallback, f in enumerate(futs):
                try:
                    s_idx, s_reqs, st, et = f.result()
                    session_results.append((s_idx, s_reqs))
                    all_reqs.extend(s_reqs)
                    start_times.append(st)
                    end_times.append(et)
                except Exception as exc:
                    err_rm = RequestMetrics(
                        label=f"burst_c{conc}_s{s_idx_fallback + 1}_error",
                        ok=False,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    session_results.append((s_idx_fallback, [err_rm]))
                    all_reqs.append(err_rm)

        m_after = scraper.scrape()
        wall_s = max(max(end_times) - min(start_times), 1e-6) if start_times else 0.0

        # Cross-slot isolation check (detects multi-slot KV/MTP leakage such as llama.cpp #28286,
        # plus stale-slot residue from earlier concurrency levels)
        cross_slot_leaks = 0
        leak_details: List[str] = []
        own_canary_ok = 0
        for s_idx, s_reqs in session_results:
            own_canary = session_canaries[s_idx]
            foreign_canaries = [
                (f"s{j + 1}", c) for j, c in enumerate(session_canaries) if j != s_idx
            ] + [("prior_level", pc) for pc in prior_level_canaries]
            session_saw_own = False
            for rm in s_reqs:
                if not rm.ok:
                    continue
                tc_dump = json.dumps(rm._tool_calls, ensure_ascii=False) if rm._tool_calls else ""
                combined = f"{rm._reasoning_text}\n{rm._content_text}\n{tc_dump}"
                if own_canary in combined:
                    session_saw_own = True
                for src_lbl, f_canary in foreign_canaries:
                    if f_canary in combined:
                        cross_slot_leaks += 1
                        detail = f"s{s_idx + 1}<-{src_lbl}({rm.label})"
                        leak_details.append(detail)
                        rm.hygiene_issues.append(f"cross_slot_leak_from:{src_lbl}")
            if session_saw_own:
                own_canary_ok += 1
        prior_level_canaries.extend(session_canaries)

        ok_reqs = [r for r in all_reqs if r.ok]
        ttfts = [r.ttft_ms for r in ok_reqs if r.ttft_ms is not None]
        dec_tps = [r.decode_tps for r in ok_reqs if r.decode_tps is not None]
        tpots = [r.tpot_ms for r in ok_reqs if r.tpot_ms is not None]
        total_out = sum(r.output_tokens for r in ok_reqs)
        total_prompt = sum(r.prompt_tokens for r in ok_reqs)
        agg_out_tps = round(total_out / wall_s, 2) if wall_s > 0 else 0.0
        eng_metrics = diff_prometheus_snapshots(m_before, m_after, all_reqs)

        summary = {
            "concurrency": conc,
            "turns_per_session": turns_per_session,
            "total_requests": len(all_reqs),
            "ok_requests": len(ok_reqs),
            "error_requests": len(all_reqs) - len(ok_reqs),
            "wall_clock_s": round(wall_s, 3),
            "total_prompt_tokens": total_prompt,
            "total_output_tokens": total_out,
            "aggregate_output_tps": agg_out_tps,
            "ttft_ms": summarize_numbers(ttfts),
            "decode_tps": summarize_numbers(dec_tps),
            "tpot_ms": summarize_numbers(tpots),
            "cross_slot_leaks": cross_slot_leaks,
            "cross_slot_leak_details": leak_details,
            "own_canary_ok": own_canary_ok,
            "isolation_passed": cross_slot_leaks == 0 and len(ok_reqs) > 0,
            "hygiene_issue_count": sum(len(r.hygiene_issues) for r in all_reqs),
        }

        mtp_str = ""
        if "mtp_mean_tokens_per_step" in eng_metrics:
            mtp_str = f" mtp_tok/step={eng_metrics['mtp_mean_tokens_per_step']}"
        elif "mtp_acceptance_rate" in eng_metrics:
            mtp_str = f" mtp_acc={eng_metrics['mtp_acceptance_rate']:.2%}"
        iso_str = f" iso={'OK' if cross_slot_leaks == 0 else f'LEAK({cross_slot_leaks})'}({own_canary_ok}/{conc})"

        log_fn(
            f"  C={conc:<2d}: ok={len(ok_reqs)}/{len(all_reqs)} wall={wall_s:.2f}s "
            f"ttft_p50={fmt_num(summary['ttft_ms']['p50'])}ms "
            f"ttft_p95={fmt_num(summary['ttft_ms']['p95'])}ms "
            f"req_tps_p50={fmt_num(summary['decode_tps']['p50'])} "
            f"agg_tps={agg_out_tps:.1f} tok/s{iso_str}{mtp_str}"
        )

        levels.append(
            {
                "concurrency": conc,
                "summary": summary,
                "engine_metrics": eng_metrics,
                "requests": [r.to_dict() for r in all_reqs],
            }
        )

    return {
        "concurrencies": concurrencies,
        "context_tokens": context_tokens,
        "turns_per_session": turns_per_session,
        "shared_prefix_ratio": shared_ratio,
        "levels": levels,
    }


# ---------------------------------------------------------------------------
# Scenario 4: Agent Functional Quality & Correctness Gate
# ---------------------------------------------------------------------------


def _validate_tool_call_schema(tc: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]], List[str]]:
    """Validate OpenAI tool_call JSON syntax and strict JSON Schema argument types."""
    errs: List[str] = []
    fn = tc.get("function") or {}
    name = str(fn.get("name") or "")
    raw_args = fn.get("arguments")
    if name not in TOOL_SCHEMA_MAP:
        errs.append(f"unknown_tool:{name}")
        return False, None, errs
    if not isinstance(raw_args, str):
        errs.append("arguments_not_string")
        return False, None, errs
    try:
        parsed = json.loads(raw_args)
    except Exception as exc:
        errs.append(f"invalid_json:{exc}")
        return False, None, errs
    if not isinstance(parsed, dict):
        errs.append("arguments_not_json_object")
        return False, None, errs

    schema = TOOL_SCHEMA_MAP[name]
    props = schema.get("properties", {})
    for req in schema.get("required", []):
        if req not in parsed:
            errs.append(f"missing_required_arg:{req}")
    for k, v in parsed.items():
        if k not in props:
            if schema.get("additionalProperties") is False:
                errs.append(f"unexpected_arg:{k}")
            continue
        expected_type = props[k].get("type")
        if expected_type == "string" and not isinstance(v, str):
            errs.append(f"arg_type_mismatch:{k}(expected_string,got_{type(v).__name__})")
        elif expected_type == "integer" and (isinstance(v, bool) or not isinstance(v, int)):
            errs.append(f"arg_type_mismatch:{k}(expected_integer,got_{type(v).__name__})")
        elif expected_type == "boolean" and not isinstance(v, bool):
            errs.append(f"arg_type_mismatch:{k}(expected_boolean,got_{type(v).__name__})")

    return len(errs) == 0, parsed, errs


class _UnsafePatchASTError(Exception):
    pass


class _PatchReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        super().__init__()
        self.value = value


_ALLOWED_PATCH_BUILTINS: Dict[str, Any] = {
    "max": max,
    "min": min,
    "round": round,
    "int": int,
    "float": float,
    "abs": abs,
    "bool": bool,
}

_ALLOWED_PATCH_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
}

_ALLOWED_PATCH_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
    ast.Not: lambda a: not a,
}

_ALLOWED_PATCH_CMPOPS = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}

_ALLOWED_REFUND_AST_NODES = (
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.If,
    ast.Return,
    ast.Pass,
    ast.Expr,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


def _validate_refund_ast(func_node: ast.FunctionDef) -> None:
    if func_node.decorator_list:
        raise _UnsafePatchASTError("decorators_not_allowed")
    if func_node.args.vararg or func_node.args.kwarg or func_node.args.kwonlyargs:
        raise _UnsafePatchASTError("unsupported_signature")

    def walk_node(node: ast.AST) -> None:
        if not isinstance(node, _ALLOWED_REFUND_AST_NODES):
            raise _UnsafePatchASTError(f"disallowed_node:{type(node).__name__}")
        if isinstance(node, ast.FunctionDef):
            for arg_node in list(node.args.posonlyargs) + list(node.args.args):
                walk_node(arg_node)
            for dflt in node.args.defaults:
                walk_node(dflt)
            for stmt in node.body:
                walk_node(stmt)
            return
        if isinstance(node, ast.arg):
            return
        if isinstance(node, ast.AnnAssign):
            walk_node(node.target)
            if node.value is not None:
                walk_node(node.value)
            return
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise _UnsafePatchASTError("disallowed_assign_target")
        if isinstance(node, ast.AugAssign):
            if not isinstance(node.target, ast.Name) or type(node.op) not in _ALLOWED_PATCH_BINOPS:
                raise _UnsafePatchASTError("disallowed_augassign")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_PATCH_BUILTINS:
                fn_name = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                raise _UnsafePatchASTError(f"disallowed_call:{fn_name}")
            if node.keywords:
                raise _UnsafePatchASTError("call_keywords_not_allowed")
        if isinstance(node, ast.Expr):
            if not (isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
                raise _UnsafePatchASTError("disallowed_expr_stmt")
        for child in ast.iter_child_nodes(node):
            walk_node(child)

    walk_node(func_node)


class _PureRefundEvaluator:
    def __init__(self, max_steps: int = 250) -> None:
        self.max_steps = max_steps
        self.steps = 0

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise _UnsafePatchASTError("eval_step_limit_exceeded")

    @staticmethod
    def _ensure_num(val: Any) -> Any:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                raise _UnsafePatchASTError("non_finite_number")
            if isinstance(val, int) and abs(val) > 10**18:
                raise _UnsafePatchASTError("integer_overflow")
            return val
        raise _UnsafePatchASTError(f"non_numeric_value:{type(val).__name__}")

    def eval_func(self, func_node: ast.FunctionDef, args: Tuple[Any, ...]) -> Any:
        param_names = [a.arg for a in list(func_node.args.posonlyargs) + list(func_node.args.args)]
        env: Dict[str, Any] = {}
        defaults = [self.eval_expr(d, env) for d in func_node.args.defaults]
        n_required = len(param_names) - len(defaults)
        if len(args) < n_required or len(args) > len(param_names):
            raise _UnsafePatchASTError("arity_mismatch")
        for idx, pname in enumerate(param_names):
            if idx < len(args):
                env[pname] = args[idx]
            else:
                env[pname] = defaults[idx - n_required]
        try:
            for stmt in func_node.body:
                self.exec_stmt(stmt, env)
        except _PatchReturnSignal as ret:
            return ret.value
        return None

    def exec_stmt(self, stmt: ast.stmt, env: Dict[str, Any]) -> None:
        self._tick()
        if isinstance(stmt, ast.Pass) or isinstance(stmt, ast.Expr):
            return
        if isinstance(stmt, ast.Return):
            val = self.eval_expr(stmt.value, env) if stmt.value is not None else None
            raise _PatchReturnSignal(val)
        if isinstance(stmt, ast.Assign):
            target = stmt.targets[0]
            assert isinstance(target, ast.Name)
            env[target.id] = self.eval_expr(stmt.value, env)
            return
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None and isinstance(stmt.target, ast.Name):
                env[stmt.target.id] = self.eval_expr(stmt.value, env)
            return
        if isinstance(stmt, ast.AugAssign):
            assert isinstance(stmt.target, ast.Name)
            cur = self._ensure_num(env[stmt.target.id])
            rhs = self._ensure_num(self.eval_expr(stmt.value, env))
            env[stmt.target.id] = self._ensure_num(_ALLOWED_PATCH_BINOPS[type(stmt.op)](cur, rhs))
            return
        if isinstance(stmt, ast.If):
            branch = stmt.body if self.eval_expr(stmt.test, env) else stmt.orelse
            for sub in branch:
                self.exec_stmt(sub, env)
            return
        raise _UnsafePatchASTError(f"unsupported_stmt:{type(stmt).__name__}")

    def eval_expr(self, expr: ast.expr, env: Dict[str, Any]) -> Any:
        self._tick()
        if isinstance(expr, ast.Constant):
            if expr.value is None or isinstance(expr.value, (int, float, bool)):
                return expr.value
            raise _UnsafePatchASTError(f"disallowed_constant:{type(expr.value).__name__}")
        if isinstance(expr, ast.Name):
            if expr.id in env:
                return env[expr.id]
            if expr.id in _ALLOWED_PATCH_BUILTINS:
                return _ALLOWED_PATCH_BUILTINS[expr.id]
            raise _UnsafePatchASTError(f"unknown_name:{expr.id}")
        if isinstance(expr, ast.UnaryOp):
            operand = self.eval_expr(expr.operand, env)
            fn = _ALLOWED_PATCH_UNARYOPS.get(type(expr.op))
            if fn is None:
                raise _UnsafePatchASTError(f"unsupported_unary:{type(expr.op).__name__}")
            if type(expr.op) is not ast.Not:
                self._ensure_num(operand)
            return fn(operand)
        if isinstance(expr, ast.BinOp):
            left = self._ensure_num(self.eval_expr(expr.left, env))
            right = self._ensure_num(self.eval_expr(expr.right, env))
            if isinstance(expr.op, ast.Pow):
                if abs(left) > 1e6 or right < 0 or right > 16:
                    raise _UnsafePatchASTError("pow_bounds_exceeded")
                return self._ensure_num(left**right)
            fn = _ALLOWED_PATCH_BINOPS.get(type(expr.op))
            if fn is None:
                raise _UnsafePatchASTError(f"unsupported_binop:{type(expr.op).__name__}")
            return self._ensure_num(fn(left, right))
        if isinstance(expr, ast.BoolOp):
            if isinstance(expr.op, ast.And):
                val: Any = True
                for v in expr.values:
                    val = self.eval_expr(v, env)
                    if not val:
                        return val
                return val
            if isinstance(expr.op, ast.Or):
                val = False
                for v in expr.values:
                    val = self.eval_expr(v, env)
                    if val:
                        return val
                return val
            raise _UnsafePatchASTError("unsupported_boolop")
        if isinstance(expr, ast.Compare):
            left = self.eval_expr(expr.left, env)
            for op, comp in zip(expr.ops, expr.comparators, strict=True):
                right = self.eval_expr(comp, env)
                fn = _ALLOWED_PATCH_CMPOPS.get(type(op))
                if fn is None:
                    raise _UnsafePatchASTError(f"unsupported_cmp:{type(op).__name__}")
                if not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(expr, ast.IfExp):
            return (
                self.eval_expr(expr.body, env)
                if self.eval_expr(expr.test, env)
                else self.eval_expr(expr.orelse, env)
            )
        if isinstance(expr, ast.Call):
            assert isinstance(expr.func, ast.Name)
            builtin_fn = _ALLOWED_PATCH_BUILTINS[expr.func.id]
            call_args = [self.eval_expr(a, env) for a in expr.args]
            return builtin_fn(*call_args)
        raise _UnsafePatchASTError(f"unsupported_expr:{type(expr).__name__}")


def _verify_needle_edit_patch(
    original_source: str, old_string: str, new_string: str
) -> Tuple[bool, str]:
    """Apply edit_file patch in memory, AST-validate, and statically evaluate calculate_prorated_refund."""
    if not old_string:
        return False, "empty_old_string"
    if old_string not in original_source:
        return False, "old_string_not_found_verbatim"
    if old_string == new_string:
        return False, "no_op_edit"

    patched = original_source.replace(old_string, new_string, 1)
    try:
        tree = ast.parse(patched)
    except SyntaxError as exc:
        return False, f"patched_syntax_error:{exc}"

    target_func_node: Optional[ast.FunctionDef] = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "calculate_prorated_refund":
            target_func_node = node
            break
    if target_func_node is None:
        return False, "calculate_prorated_refund_missing_after_patch"

    try:
        _validate_refund_ast(target_func_node)
        cases = [
            ((10000, 15, 30), 5000),
            ((10000, 30, 30), 10000),
            ((10000, 0, 30), 0),
            ((10000, 45, 30), 10000),
            ((10000, -5, 30), 0),
            ((12345, 10, 30), 4115),
        ]
        evaluator = _PureRefundEvaluator(max_steps=250)
        for args, expected in cases:
            got = evaluator.eval_func(target_func_node, args)
            if got != expected:
                return False, f"unit_test_failed:args={args},expected={expected},got={got}"
    except _UnsafePatchASTError as exc:
        return False, f"unsafe_ast:{exc}"
    except Exception as exc:
        return False, f"patch_eval_error:{type(exc).__name__}:{exc}"

    return True, "all_6_unit_tests_passed"


def run_quality_scenario(
    *,
    client: OpenAIClient,
    scraper: MetricsScraper,
    generator: SyntheticRepoGenerator,
    model: str,
    needle_context_tokens: int,
    quality_max_tokens: int,
    temperature: float,
    top_p: Optional[float],
    seed: int,
    run_salt: str,
    allow_no_thinking: bool,
    log_fn,
) -> Dict[str, Any]:
    log_fn(
        f"[Scenario 4: quality] 5 functional correctness checks "
        f"(needle_ctx~{needle_context_tokens}, max_tokens={quality_max_tokens})"
    )
    m_before = scraper.scrape()
    checks: List[Dict[str, Any]] = []
    all_req_metrics: List[RequestMetrics] = []

    def _thinking_ok(res: RequestMetrics) -> Tuple[bool, str]:
        if res.reasoning_mode == "malformed_think_tags":
            return False, "malformed_or_unclosed_think_tags"
        if any("think_tag" in iss for iss in res.hygiene_issues):
            return False, ",".join(res.hygiene_issues)
        if not allow_no_thinking and res.reasoning_mode == "none":
            return False, "thinking_not_observed(pass --allow-no-thinking for non-thinking mode)"
        return True, res.reasoning_mode

    # Check 1: Single structured tool call
    r1 = client.stream_chat_completion(
        label="quality_single_tool_call",
        model=model,
        messages=[
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Call `read_file` to inspect `src/core/engine.py` from line 40 to line 120. "
                    "Emit the tool call now."
                ),
            },
        ],
        tools=AGENT_TOOLS,
        max_tokens=quality_max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed + 1,
    )
    all_req_metrics.append(r1)
    c1_errs: List[str] = []
    if not r1.ok:
        c1_errs.append(f"request_failed:{r1.error}")
    else:
        if r1.raw_tool_leak:
            c1_errs.append("raw_tool_call_leaked_in_content")
        if len(r1._tool_calls) != 1:
            c1_errs.append(f"expected_1_tool_call,got_{len(r1._tool_calls)}")
        if r1._tool_calls:
            valid, args, s_errs = _validate_tool_call_schema(r1._tool_calls[0])
            c1_errs.extend(s_errs)
            fn_name = r1._tool_calls[0].get("function", {}).get("name")
            if fn_name != "read_file":
                c1_errs.append(f"expected_read_file,got_{fn_name}")
            if valid and args is not None:
                if args.get("path", "").lstrip("./") != "src/core/engine.py":
                    c1_errs.append(f"wrong_path:{args.get('path')}")
                if args.get("start_line") != 40 or args.get("end_line") != 120:
                    c1_errs.append(
                        f"wrong_lines:start={args.get('start_line')},end={args.get('end_line')}"
                    )
        if r1.reasoning_mode == "malformed_think_tags":
            c1_errs.append("malformed_or_unclosed_think_tags")
        if any(i.startswith(("ngram_", "consecutive_", "garbled_")) for i in r1.hygiene_issues):
            c1_errs.extend(r1.hygiene_issues)
    checks.append(
        {
            "name": "single_tool_call",
            "passed": len(c1_errs) == 0,
            "errors": c1_errs,
            "reasoning_mode": r1.reasoning_mode,
            "metrics": r1.to_dict(),
        }
    )

    # Check 2: Parallel tool calls (3 independent tools in one turn)
    r2 = client.stream_chat_completion(
        label="quality_parallel_tool_calls",
        model=model,
        messages=[
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "In a SINGLE turn with parallel tool calls, do all three of the following:\n"
                    "1. Read `config/runtime.yaml` lines 1 to 60 using `read_file`.\n"
                    "2. Read `src/scheduler/worker.py` lines 1 to 80 using `read_file`.\n"
                    "3. Check repository status with `git_status` (`short: true`).\n"
                    "Call all three tools in parallel right now."
                ),
            },
        ],
        tools=AGENT_TOOLS,
        max_tokens=quality_max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed + 2,
    )
    all_req_metrics.append(r2)
    c2_errs: List[str] = []
    if not r2.ok:
        c2_errs.append(f"request_failed:{r2.error}")
    else:
        if r2.raw_tool_leak:
            c2_errs.append("raw_tool_call_leaked_in_content")
        if len(r2._tool_calls) < 3:
            c2_errs.append(f"expected_3_parallel_tool_calls,got_{len(r2._tool_calls)}")
        seen_targets = set()
        for idx, tc in enumerate(r2._tool_calls):
            valid, args, s_errs = _validate_tool_call_schema(tc)
            if not valid:
                c2_errs.extend([f"tc[{idx}]:{e}" for e in s_errs])
                continue
            fn_name = tc.get("function", {}).get("name")
            if fn_name == "read_file" and args:
                p = str(args.get("path", "")).lstrip("./")
                seen_targets.add(f"read:{p}")
            elif fn_name == "git_status":
                seen_targets.add("git_status")
        for req_target in ("read:config/runtime.yaml", "read:src/scheduler/worker.py", "git_status"):
            if req_target not in seen_targets:
                c2_errs.append(f"missing_expected_call:{req_target}")
        if r2.reasoning_mode == "malformed_think_tags":
            c2_errs.append("malformed_or_unclosed_think_tags")
        if any(i.startswith(("ngram_", "consecutive_", "garbled_")) for i in r2.hygiene_issues):
            c2_errs.extend(r2.hygiene_issues)
    checks.append(
        {
            "name": "parallel_tool_calls",
            "passed": len(c2_errs) == 0,
            "errors": c2_errs,
            "tool_calls_count": len(r2._tool_calls),
            "reasoning_mode": r2.reasoning_mode,
            "metrics": r2.to_dict(),
        }
    )

    # Check 3: Reasoning separation, hygiene & debugging correctness (no tools needed)
    r3 = client.stream_chat_completion(
        label="quality_reasoning_separation",
        model=model,
        messages=[
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Do NOT call any tool. Carefully analyze this Python function:\n\n"
                    "```python\n"
                    "def sliding_window_max_sum(nums: list[int], k: int) -> int:\n"
                    "    cur = sum(nums[:k])\n"
                    "    best = cur\n"
                    "    for i in range(k, len(nums) - 1):\n"
                    "        cur += nums[i] - nums[i - k]\n"
                    "        if cur > best:\n"
                    "            best = cur\n"
                    "    return best\n"
                    "```\n\n"
                    "Evaluate what `sliding_window_max_sum([2, 1, 5, 1, 3, 9], 3)` currently returns vs "
                    "what the fixed function should return.\n"
                    'Respond ONLY with a single JSON object matching: `{"buggy_output": <int>, "fixed_output": <int>, "bug_type": "off_by_one"}`.'
                ),
            },
        ],
        tools=AGENT_TOOLS,
        max_tokens=quality_max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed + 3,
    )
    all_req_metrics.append(r3)
    c3_errs: List[str] = []
    if not r3.ok:
        c3_errs.append(f"request_failed:{r3.error}")
    else:
        t_ok, t_detail = _thinking_ok(r3)
        if not t_ok:
            c3_errs.append(t_detail)
        if r3._tool_calls:
            c3_errs.append(f"unexpected_tool_calls:{r3.tool_call_names}")
        if r3.hygiene_issues:
            c3_errs.extend(r3.hygiene_issues)
        if not r3._clean_content.strip():
            c3_errs.append("empty_final_content")
        else:
            # Extract JSON object from clean_content (handles optional ```json fences or prose)
            parsed_ans: Optional[Dict[str, Any]] = None
            last_json_err: Optional[str] = None
            for m_json in re.finditer(r"\{[^{}]*\}", r3._clean_content, re.DOTALL):
                try:
                    cand = json.loads(m_json.group(0))
                    if isinstance(cand, dict) and ("buggy_output" in cand or "fixed_output" in cand):
                        parsed_ans = cand
                        break
                except Exception as exc:
                    last_json_err = str(exc)
            if parsed_ans is None:
                c3_errs.append(
                    f"invalid_answer_json:{last_json_err}"
                    if last_json_err
                    else "json_object_not_found_in_final_content"
                )
            else:
                # [2,1,5]=8, [1,5,1]=7, [5,1,3]=9 (buggy stops before index 5), [1,3,9]=13 (fixed)
                if parsed_ans.get("buggy_output") != 9:
                    c3_errs.append(
                        f"wrong_buggy_output:{parsed_ans.get('buggy_output')}(expected_9)"
                    )
                if parsed_ans.get("fixed_output") != 13:
                    c3_errs.append(
                        f"wrong_fixed_output:{parsed_ans.get('fixed_output')}(expected_13)"
                    )
    checks.append(
        {
            "name": "reasoning_separation_hygiene",
            "passed": len(c3_errs) == 0,
            "errors": c3_errs,
            "reasoning_mode": r3.reasoning_mode,
            "reasoning_chars": r3.reasoning_chars,
            "metrics": r3.to_dict(),
        }
    )

    # Check 4: Strict typed JSON schema arguments (boolean & string types)
    r4 = client.stream_chat_completion(
        label="quality_strict_json_types",
        model=model,
        messages=[
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Call `grep_search` with exact arguments:\n"
                    "- `pattern`: `def calculate_`\n"
                    "- `path`: `services/billing`\n"
                    "- `glob`: `*.py`\n"
                    "- `case_sensitive`: `false` (JSON boolean, NOT a string)\n"
                    "Emit the tool call now."
                ),
            },
        ],
        tools=AGENT_TOOLS,
        max_tokens=quality_max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed + 4,
    )
    all_req_metrics.append(r4)
    c4_errs: List[str] = []
    if not r4.ok:
        c4_errs.append(f"request_failed:{r4.error}")
    else:
        if len(r4._tool_calls) < 1:
            c4_errs.append("no_tool_call_emitted")
        else:
            tc = r4._tool_calls[0]
            valid, args, s_errs = _validate_tool_call_schema(tc)
            c4_errs.extend(s_errs)
            if tc.get("function", {}).get("name") != "grep_search":
                c4_errs.append(f"wrong_tool:{tc.get('function', {}).get('name')}")
            if valid and args is not None:
                if args.get("pattern") != "def calculate_":
                    c4_errs.append(f"wrong_pattern:{args.get('pattern')}")
                if args.get("path", "").rstrip("/") != "services/billing":
                    c4_errs.append(f"wrong_path:{args.get('path')}")
                if args.get("glob") != "*.py":
                    c4_errs.append(f"wrong_glob:{args.get('glob')}")
                if args.get("case_sensitive") is not False:
                    c4_errs.append(f"wrong_case_sensitive:{args.get('case_sensitive')!r}")
        if r4.reasoning_mode == "malformed_think_tags":
            c4_errs.append("malformed_or_unclosed_think_tags")
        if any(i.startswith(("ngram_", "consecutive_", "garbled_")) for i in r4.hygiene_issues):
            c4_errs.extend(r4.hygiene_issues)
    checks.append(
        {
            "name": "strict_json_arg_types",
            "passed": len(c4_errs) == 0,
            "errors": c4_errs,
            "reasoning_mode": r4.reasoning_mode,
            "metrics": r4.to_dict(),
        }
    )

    # Check 5: Long-context (~32K token) codebase needle bug retrieval + exact edit_file patch
    needle_salt = f"{run_salt}-needle-{uuid.uuid4().hex[:6]}"
    needle_repo_text, needle_info = generator.build_needle_repo(
        target_tokens=max(4096, needle_context_tokens - 1200),
        salt=needle_salt,
        seed=seed + 999,
    )
    needle_messages: List[Dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{needle_repo_text}\n\n"
                "## Production Billing Incident\n"
                "Customers canceling mid-cycle are receiving prorated refunds that are 100x too large. "
                "Per specification, the billing proration helper must compute "
                "`unused_ratio = remaining_seconds / total_period_seconds`, clamp it to `[0.0, 1.0]`, "
                "and return `round(amount_cents * unused_ratio)` in integer cents.\n\n"
                "The complete verbatim source of every file is already provided in the repository snapshot above. "
                "Find the exact buggy file and function, and emit an `edit_file` tool call with verbatim "
                "`old_string` and corrected `new_string` to fix the bug (if you call `read_file` first to confirm, "
                "you will receive the file contents and can emit `edit_file` on the next turn)."
            ),
        },
    ]
    r5 = client.stream_chat_completion(
        label="quality_long_context_bug_needle",
        model=model,
        messages=needle_messages,
        tools=AGENT_TOOLS,
        max_tokens=quality_max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed + 5,
    )
    all_req_metrics.append(r5)
    r5_final = r5
    r5_turns = 1
    if r5.ok:
        edit_tcs = [
            tc for tc in r5._tool_calls if tc.get("function", {}).get("name") == "edit_file"
        ]
        if not edit_tcs and r5._tool_calls:
            # Realistic agent behavior: model may call read_file/search_code first to verify
            # exact lines before issuing edit_file. Provide synthetic tool output for 1 follow-up turn.
            decoy_map = {p.lstrip("./"): c for p, c in DECOY_BILLING_FILES}
            needle_path_clean = needle_info["needle_path"].lstrip("./")
            asst_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": r5._clean_content or None,
                "tool_calls": r5._tool_calls,
            }
            if r5._reasoning_text:
                asst_msg["reasoning_content"] = r5._reasoning_text
            followup_msgs = list(needle_messages) + [asst_msg]
            for tc_idx, tc in enumerate(r5._tool_calls):
                tc_id = tc.get("id") or f"call_needle_{tc_idx}"
                fn_name = tc.get("function", {}).get("name", "")
                try:
                    fn_args = json.loads(tc.get("function", {}).get("arguments") or "{}")
                except Exception:
                    fn_args = {}
                if fn_name == "read_file":
                    req_path = str(fn_args.get("path", "")).lstrip("./")
                    if req_path.endswith(needle_path_clean):
                        tool_out = needle_info["needle_content"]
                    elif req_path in decoy_map:
                        tool_out = decoy_map[req_path]
                    else:
                        tool_out = f"File '{req_path}' is already shown in the repository snapshot above."
                elif fn_name == "search_code":
                    tool_out = f"{needle_info['needle_path']}:1: def compute_prorated_refund_cents(...)"
                else:
                    tool_out = "OK. Please now emit the `edit_file` tool call with the exact patch."
                followup_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": tool_out,
                    }
                )
            r5_t2 = client.stream_chat_completion(
                label="quality_long_context_bug_needle_turn2",
                model=model,
                messages=followup_msgs,
                tools=AGENT_TOOLS,
                max_tokens=quality_max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed + 6,
            )
            all_req_metrics.append(r5_t2)
            r5_final = r5_t2
            r5_turns = 2

    c5_errs: List[str] = []
    patch_note = ""
    if not r5_final.ok:
        c5_errs.append(f"request_failed:{r5_final.error}")
    else:
        if r5.raw_tool_leak or r5_final.raw_tool_leak:
            c5_errs.append("raw_tool_call_leaked_in_content")
        edit_tcs = [
            tc for tc in r5_final._tool_calls if tc.get("function", {}).get("name") == "edit_file"
        ]
        if not edit_tcs:
            c5_errs.append(f"expected_edit_file_call,got:{r5_final.tool_call_names}")
        else:
            valid, args, s_errs = _validate_tool_call_schema(edit_tcs[0])
            c5_errs.extend(s_errs)
            if valid and args is not None:
                got_path = str(args.get("path", "")).lstrip("./")
                if not got_path.endswith(needle_info["needle_path"]):
                    c5_errs.append(
                        f"wrong_file_path:{got_path}(expected_{needle_info['needle_path']})"
                    )
                else:
                    p_ok, patch_note = _verify_needle_edit_patch(
                        needle_info["needle_content"],
                        str(args.get("old_string", "")),
                        str(args.get("new_string", "")),
                    )
                    if not p_ok:
                        c5_errs.append(patch_note)
        if r5.reasoning_mode == "malformed_think_tags" or r5_final.reasoning_mode == "malformed_think_tags":
            c5_errs.append("malformed_or_unclosed_think_tags")
        for rm in (r5, r5_final):
            if any(i.startswith(("ngram_", "consecutive_", "garbled_")) for i in rm.hygiene_issues):
                c5_errs.extend(rm.hygiene_issues)

    checks.append(
        {
            "name": "long_context_bug_needle",
            "passed": len(c5_errs) == 0,
            "errors": c5_errs,
            "patch_verification": patch_note,
            "turns_used": r5_turns,
            "needle_prompt_tokens": r5.prompt_tokens,
            "needle_depth_pct": needle_info["needle_depth_pct"],
            "reasoning_mode": r5_final.reasoning_mode,
            "metrics": r5_final.to_dict(),
        }
    )

    m_after = scraper.scrape()

    for chk in checks:
        status_str = "PASS" if chk["passed"] else f"FAIL ({'; '.join(chk['errors'])})"
        extra = (
            f" prompt={chk['needle_prompt_tokens']} depth={chk['needle_depth_pct']}%"
            if "needle_prompt_tokens" in chk
            else ""
        )
        log_fn(f"  [{chk['name']}] {status_str} (reasoning={chk.get('reasoning_mode')}){extra}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count,
        "total": len(checks),
        "gate_passed": passed_count == len(checks),
        "checks": checks,
        "engine_metrics": diff_prometheus_snapshots(m_before, m_after, all_req_metrics),
    }


# ---------------------------------------------------------------------------
# Markdown Reporting & --compare Side-by-Side Mode
# ---------------------------------------------------------------------------


def _format_mtp_brief(eng: Optional[Dict[str, Any]]) -> str:
    if not eng:
        return "-"
    parts: List[str] = []
    if eng.get("mtp_mean_tokens_per_step") is not None:
        parts.append(f"{eng['mtp_mean_tokens_per_step']:.2f} tok/step")
    if eng.get("mtp_acceptance_rate") is not None:
        parts.append(f"{eng['mtp_acceptance_rate'] * 100:.1f}% acc")
    if eng.get("prefix_cache_hit_rate") is not None:
        parts.append(f"cache {eng['prefix_cache_hit_rate'] * 100:.0f}%")
    if eng.get("kv_cache_usage_pct") is not None:
        parts.append(f"KV {eng['kv_cache_usage_pct']:.0f}%")
    return ", ".join(parts) if parts else "-"


def render_single_markdown(report: Dict[str, Any]) -> str:
    meta = report.get("metadata", {})
    lines: List[str] = [
        f"# Agent Workload Benchmark Report: `{meta.get('tag', 'unnamed')}`",
        "",
        f"- **Model**: `{meta.get('model')}`",
        f"- **Server**: `{meta.get('base_url')}` | **Timestamp (UTC)**: `{meta.get('timestamp_utc')}`",
        f"- **Sampling**: `temp={meta.get('temperature')}`, `top_p={meta.get('top_p')}`, `extra_body={json.dumps(meta.get('extra_body') or {})}`",
        f"- **Tokenizer Calibration**: `{meta.get('tokenizer_calibration', {}).get('chars_per_token')}` chars/tok",
        "",
    ]

    scenarios = report.get("scenarios", {})

    # Quality Gate
    qual = scenarios.get("quality")
    if qual:
        gate_str = "PASS" if qual.get("gate_passed") else "FAIL"
        lines.append(f"## Functional Quality Gate: **{gate_str}** ({qual.get('passed')}/{qual.get('total')})")
        lines.append("")
        lines.append("| Check | Result | Reasoning Mode | Prompt Tok | Out Tok | Decode TPS | Notes |")
        lines.append("| :--- | :---: | :--- | ---: | ---: | ---: | :--- |")
        for chk in qual.get("checks", []):
            rm = chk.get("metrics", {})
            note = chk.get("patch_verification") or ""
            if chk.get("errors"):
                note = "; ".join(chk["errors"])
            lines.append(
                f"| `{chk['name']}` | {'PASS' if chk['passed'] else '**FAIL**'} | "
                f"{chk.get('reasoning_mode', '-')} | {fmt_int(rm.get('prompt_tokens'))} | "
                f"{fmt_int(rm.get('output_tokens'))} | {fmt_num(rm.get('decode_tps'))} | {note} |"
            )
        lines.append("")

    # Scenario 1: Prefix Cache
    pfx = scenarios.get("prefix")
    if pfx and pfx.get("entries"):
        lines.append("## 1. Single-Turn Cold vs Warm Prefix Cache")
        lines.append("")
        lines.append(
            "| Target | Actual Prompt | Cold TTFT (ms) | Warm TTFT p50 (ms) | Speedup | Cached % | Cold TPS | Warm TPS p50 | Warm TPOT (ms) | Engine/MTP |"
        )
        lines.append(
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
        )
        for e in pfx["entries"]:
            s = e["summary"]
            cached_str = (
                f"{s['warm_cached_ratio'] * 100:.0f}%" if s.get("warm_cached_ratio") is not None else "-"
            )
            lines.append(
                f"| {fmt_int(e['target_tokens'])} | {fmt_int(s.get('actual_prompt_tokens'))} | "
                f"{fmt_num(s.get('cold_ttft_ms'))} | {fmt_num(s.get('warm_ttft_p50_ms'))} | "
                f"{fmt_num(s.get('cache_speedup_x'), 2, 'x')} | {cached_str} | "
                f"{fmt_num(s.get('cold_decode_tps'))} | {fmt_num(s.get('warm_decode_tps_p50'))} | "
                f"{fmt_num(s.get('warm_tpot_p50_ms'), 2)} | {_format_mtp_brief(e.get('engine_metrics'))} |"
            )
        lines.append("")

    # Scenario 2: Multi-Turn Trajectory
    trj = scenarios.get("trajectory")
    if trj and trj.get("turns"):
        s = trj["summary"]
        lines.append("## 2. Multi-Turn Agent Trajectory Replay")
        lines.append("")
        lines.append(
            f"- **Wall Clock**: `{fmt_num(s.get('total_wall_clock_s'), 2, 's')}` "
            f"(TTFT `{fmt_num(s.get('total_ttft_s'), 2, 's')}` + Decode `{fmt_num(s.get('total_decode_s'), 2, 's')}`) | "
            f"**Overall Decode TPS**: `{fmt_num(s.get('overall_decode_tps'))} tok/s` | "
            f"**Context Growth**: `{fmt_int(s.get('min_prompt_tokens'))} -> {fmt_int(s.get('max_prompt_tokens'))} tok` | "
            f"**Engine/MTP**: `{_format_mtp_brief(trj.get('engine_metrics'))}`"
        )
        lines.append("")
        lines.append("| Turn | Prompt Tok | +Delta | Cached | Out Tok | TTFT (ms) | Decode TPS | Tools |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for t in trj["turns"]:
            tools_s = ", ".join(t.get("tool_call_names") or []) or "-"
            lines.append(
                f"| {t['turn']} | {fmt_int(t.get('prompt_tokens'))} | +{fmt_int(t.get('new_prompt_tokens_delta'))} | "
                f"{fmt_int(t.get('cached_tokens'))} | {fmt_int(t.get('output_tokens'))} | "
                f"{fmt_num(t.get('ttft_ms'))} | {fmt_num(t.get('decode_tps'))} | {tools_s} |"
            )
        lines.append("")

    # Scenario 3: Concurrent Burst
    burst = scenarios.get("burst")
    if burst and burst.get("levels"):
        lines.append("## 3. Concurrent Agent Burst Scaling")
        lines.append("")
        lines.append(
            "| Concurrency | OK/Tot | Isolation | Wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | Req TPS p50 | Req TPS p95 | Agg Out TPS | Engine/MTP |"
        )
        lines.append(
            "| ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
        )
        for lvl in burst["levels"]:
            s = lvl["summary"]
            leaks = s.get("cross_slot_leaks", 0)
            iso_cell = (
                f"OK ({s.get('own_canary_ok', '-')}/{lvl['concurrency']})"
                if leaks == 0
                else f"**LEAK ({leaks})**"
            )
            lines.append(
                f"| C={lvl['concurrency']} | {s['ok_requests']}/{s['total_requests']} | "
                f"{iso_cell} | {fmt_num(s.get('wall_clock_s'), 2)} | "
                f"{fmt_num(s['ttft_ms'].get('p50'))} | {fmt_num(s['ttft_ms'].get('p95'))} | "
                f"{fmt_num(s['decode_tps'].get('p50'))} | {fmt_num(s['decode_tps'].get('p95'))} | "
                f"**{fmt_num(s.get('aggregate_output_tps'))}** | {_format_mtp_brief(lvl.get('engine_metrics'))} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_compare_markdown(reports: List[Dict[str, Any]]) -> str:
    tags = [r.get("metadata", {}).get("tag") or f"run_{i + 1}" for i, r in enumerate(reports)]
    base = reports[0]
    lines: List[str] = [
        f"# Agent Benchmark Comparison ({len(reports)} runs; baseline = `{tags[0]}`)",
        "",
        "## Overview & Quality Gate",
        "",
        "| Run Tag | Model | Quality Gate | Needle Bug | Reasoning Mode | Hygiene Issues |",
        "| :--- | :--- | :---: | :---: | :--- | ---: |",
    ]

    for tag, r in zip(tags, reports, strict=True):
        meta = r.get("metadata", {})
        sc = r.get("scenarios", {})
        qual = sc.get("quality") or {}
        gate = (
            f"{'PASS' if qual.get('gate_passed') else '**FAIL**'} ({qual.get('passed', 0)}/{qual.get('total', 0)})"
            if qual
            else "-"
        )
        needle_chk = next(
            (c for c in qual.get("checks", []) if c.get("name") == "long_context_bug_needle"), None
        )
        needle_str = ("PASS" if needle_chk["passed"] else "**FAIL**") if needle_chk else "-"
        r_modes = sorted(
            {c.get("reasoning_mode") for c in qual.get("checks", []) if c.get("reasoning_mode")}
        )
        hygiene = 0
        if sc.get("prefix"):
            hygiene += sum(e["summary"].get("hygiene_issue_count", 0) for e in sc["prefix"].get("entries", []))
        if sc.get("trajectory"):
            hygiene += sc["trajectory"].get("summary", {}).get("hygiene_issue_count", 0)
        if sc.get("burst"):
            hygiene += sum(lvl["summary"].get("hygiene_issue_count", 0) for lvl in sc["burst"].get("levels", []))
        lines.append(
            f"| `{tag}` | `{meta.get('model', '-')}` | {gate} | {needle_str} | "
            f"{', '.join(r_modes) or '-'} | {hygiene} |"
        )
    lines.append("")

    # Prefix comparison across union of context lengths
    all_lengths = sorted(
        {
            e["target_tokens"]
            for r in reports
            for e in (r.get("scenarios", {}).get("prefix") or {}).get("entries", [])
        }
    )
    if all_lengths:
        lines.append("## 1. Prefix Cache Comparison (Warm TTFT p50 / Warm Decode TPS)")
        lines.append("")
        hdr = "| Context | " + " | ".join(f"`{t}`" for t in tags) + " |"
        sep = "| ---: | " + " | ".join("---:" for _ in tags) + " |"
        lines.extend([hdr, sep])
        for ctx in all_lengths:
            base_entry = next(
                (
                    e
                    for e in (base.get("scenarios", {}).get("prefix") or {}).get("entries", [])
                    if e["target_tokens"] == ctx
                ),
                None,
            )
            base_tps = base_entry["summary"].get("warm_decode_tps_p50") if base_entry else None
            row = [f"~{ctx // 1024}K ({ctx})"]
            for i, r in enumerate(reports):
                entry = next(
                    (
                        e
                        for e in (r.get("scenarios", {}).get("prefix") or {}).get("entries", [])
                        if e["target_tokens"] == ctx
                    ),
                    None,
                )
                if not entry:
                    row.append("-")
                else:
                    s = entry["summary"]
                    delta = fmt_delta(s.get("warm_decode_tps_p50"), base_tps) if i > 0 else ""
                    row.append(
                        f"C:{fmt_num(s.get('cold_ttft_ms'), 0)}ms / "
                        f"W:{fmt_num(s.get('warm_ttft_p50_ms'), 0)}ms / "
                        f"**{fmt_num(s.get('warm_decode_tps_p50'))}** tok/s{delta}"
                    )
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # Trajectory comparison
    if any((r.get("scenarios", {}).get("trajectory")) for r in reports):
        lines.append("## 2. Multi-Turn Trajectory Replay Comparison")
        lines.append("")
        lines.append("| Run Tag | Wall Clock (s) | Avg TTFT (ms) | Warm TTFT (ms) | Overall Decode TPS | MTP / Engine |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
        base_trj = (base.get("scenarios", {}).get("trajectory") or {}).get("summary", {})
        for i, (tag, r) in enumerate(zip(tags, reports, strict=True)):
            trj = r.get("scenarios", {}).get("trajectory")
            if not trj:
                lines.append(f"| `{tag}` | - | - | - | - | - |")
                continue
            s = trj.get("summary", {})
            d_wall = fmt_delta(s.get("total_wall_clock_s"), base_trj.get("total_wall_clock_s"), False) if i > 0 else ""
            d_tps = fmt_delta(s.get("overall_decode_tps"), base_trj.get("overall_decode_tps"), True) if i > 0 else ""
            lines.append(
                f"| `{tag}` | **{fmt_num(s.get('total_wall_clock_s'), 2)}s**{d_wall} | "
                f"{fmt_num(s.get('avg_ttft_ms'))} | {fmt_num(s.get('warm_turns_avg_ttft_ms'))} | "
                f"**{fmt_num(s.get('overall_decode_tps'))}**{d_tps} | {_format_mtp_brief(trj.get('engine_metrics'))} |"
            )
        lines.append("")

    # Concurrent Burst comparison
    all_concs = sorted(
        {
            lvl["concurrency"]
            for r in reports
            for lvl in (r.get("scenarios", {}).get("burst") or {}).get("levels", [])
        }
    )
    if all_concs:
        lines.append("## 3. Concurrent Burst Scaling (Req TPS p50 | Agg Out TPS | TTFT p95 | MTP)")
        lines.append("")
        hdr = "| Concurrency | " + " | ".join(f"`{t}`" for t in tags) + " |"
        sep = "| :---: | " + " | ".join("---:" for _ in tags) + " |"
        lines.extend([hdr, sep])
        for conc in all_concs:
            base_lvl = next(
                (
                    lvl
                    for lvl in (base.get("scenarios", {}).get("burst") or {}).get("levels", [])
                    if lvl["concurrency"] == conc
                ),
                None,
            )
            base_agg = base_lvl["summary"].get("aggregate_output_tps") if base_lvl else None
            row = [f"C={conc}"]
            for i, r in enumerate(reports):
                lvl = next(
                    (
                        item
                        for item in (r.get("scenarios", {}).get("burst") or {}).get("levels", [])
                        if item["concurrency"] == conc
                    ),
                    None,
                )
                if not lvl:
                    row.append("-")
                else:
                    s = lvl["summary"]
                    eng = lvl.get("engine_metrics") or {}
                    d_agg = fmt_delta(s.get("aggregate_output_tps"), base_agg) if i > 0 else ""
                    mtp_part = ""
                    if eng.get("mtp_mean_tokens_per_step") is not None:
                        mtp_part = f" · MTP {eng['mtp_mean_tokens_per_step']:.2f} tok/step"
                    elif eng.get("mtp_acceptance_rate") is not None:
                        mtp_part = f" · MTP {eng['mtp_acceptance_rate'] * 100:.0f}%"
                    leaks = s.get("cross_slot_leaks", 0)
                    leak_part = f" · **LEAK:{leaks}**" if leaks else ""
                    row.append(
                        f"{fmt_num(s['decode_tps'].get('p50'))} / "
                        f"**{fmt_num(s.get('aggregate_output_tps'))}**{d_agg} tok/s "
                        f"(p95 TTFT {fmt_num(s['ttft_ms'].get('p95'), 0)}ms{mtp_part}{leak_part})"
                    )
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Main Entrypoint
# ---------------------------------------------------------------------------


def _parse_int_csv(val: str) -> List[int]:
    items = [int(x.strip()) for x in val.split(",") if x.strip()]
    if not items:
        raise argparse.ArgumentTypeError(f"Expected non-empty comma-separated integers, got {val!r}")
    return items


def _parse_headers(raw_headers: Optional[List[str]]) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    for h in raw_headers or []:
        if ":" not in h:
            raise ValueError(f"Invalid --header format (expected 'Key: Value'): {h!r}")
        k, v = h.split(":", 1)
        headers[k.strip()] = v.strip()
    return headers


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bench_agent.py",
        description=(
            "Reproducible Agent workload benchmark for OpenAI-compatible LLM inference servers "
            "(thinking + tool calling, prefix cache, multi-turn trajectory, concurrent bursts, "
            "functional quality gate, and Prometheus /metrics scraping)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    mode = p.add_argument_group("Mode & Connection")
    mode.add_argument("--base-url", help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8000/v1)")
    mode.add_argument("--model", help="Model ID (auto-detected from GET /v1/models if omitted)")
    mode.add_argument("--tag", help="Label identifying this engine/quant/MTP config (e.g. sglang-fp8-mtp3)")
    mode.add_argument("--api-key", help="Bearer API key (prefer --api-key-file or BASALT_KEY / OPENAI_API_KEY env var)")
    mode.add_argument("--api-key-file", help="Path to file containing Bearer API key")
    mode.add_argument("--header", action="append", help="Extra HTTP header 'Key: Value' (repeatable)")
    mode.add_argument("--timeout", type=float, default=300.0, help="Per-request socket timeout in seconds")
    mode.add_argument("--insecure", action="store_true", help="Disable TLS certificate verification")
    mode.add_argument("--no-stream-options", action="store_true", help="Do not send stream_options.include_usage")
    mode.add_argument("--metrics-url", help="Override Prometheus /metrics URL (default: <server_root>/metrics)")
    mode.add_argument("--no-metrics", action="store_true", help="Disable Prometheus /metrics scraping")
    mode.add_argument(
        "--compare",
        nargs="+",
        metavar="RUN_JSON",
        help="Compare 2 or more saved JSON benchmark files side by side and exit",
    )

    sc = p.add_argument_group("Scenarios & Workload Sizing")
    sc.add_argument(
        "--scenarios",
        default="all",
        help="Comma-separated scenarios to run: quality,prefix,trajectory,burst or 'all'",
    )
    sc.add_argument(
        "--quick",
        action="store_true",
        help="Quick smoke-test sizing (lengths=2048,8192; concurrency=1,2,4; 4 turns; 8K needle)",
    )
    sc.add_argument(
        "--context-lengths",
        default=None,
        help="Comma-separated target context token lengths for Scenario 1 (default: 4096,16384,32768,65536; --quick: 2048,8192)",
    )
    sc.add_argument(
        "--warm-runs",
        type=int,
        default=None,
        help="Warm prefix-cache runs per context length (default: 2; --quick: 1)",
    )
    sc.add_argument(
        "--trajectory-turns",
        type=int,
        default=None,
        help="Number of turns in Scenario 2 trajectory (default: 7; --quick: 4)",
    )
    sc.add_argument(
        "--trajectory-base-tokens",
        type=int,
        default=None,
        help="Initial context token size for Turn 1 of Scenario 2 (default: 6000; --quick: 3000)",
    )
    sc.add_argument(
        "--concurrency",
        default=None,
        help="Comma-separated concurrency levels for Scenario 3 burst (default: 1,2,4,8; --quick: 1,2,4)",
    )
    sc.add_argument(
        "--burst-context-tokens",
        type=int,
        default=None,
        help="Per-session initial context length for Scenario 3 burst (default: 16384; --quick: 4096)",
    )
    sc.add_argument(
        "--burst-turns",
        type=int,
        default=None,
        help="Sequential turns per concurrent session in Scenario 3 (default: 2)",
    )
    sc.add_argument(
        "--burst-shared-prefix-ratio",
        type=float,
        default=0.5,
        help="Fraction (0.0-0.95) of burst context shared across concurrent sessions",
    )
    sc.add_argument(
        "--needle-context-tokens",
        type=int,
        default=None,
        help="Target context length for Scenario 4 long-context bug needle check (default: 32768; --quick: 8192)",
    )

    gen = p.add_argument_group("Generation & Control")
    gen.add_argument("--max-tokens", type=int, default=768, help="Max output tokens for prefix/trajectory/burst")
    gen.add_argument(
        "--quality-max-tokens",
        type=int,
        default=2048,
        help="Max output tokens for Scenario 4 quality checks (higher headroom for thinking)",
    )
    gen.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    gen.add_argument("--top-p", type=float, default=None, help="Optional top_p sampling parameter")
    gen.add_argument("--seed", type=int, default=42, help="Deterministic RNG & request seed")
    gen.add_argument("--run-salt", help="Override unique cache-busting salt (default: random UUID per run)")
    gen.add_argument(
        "--extra-body",
        help='Optional JSON dict merged into request body, e.g. \'{"top_k":20,"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":true}}\'',
    )
    gen.add_argument(
        "--history-reasoning",
        choices=("auto", "preserve", "strip"),
        default="auto",
        help=(
            "Multi-turn assistant reasoning history policy: 'auto' preserves reasoning_content "
            "(or inline <think>) when preserve_thinking is enabled in --extra-body; "
            "'preserve' always includes it; 'strip' always strips it"
        ),
    )
    gen.add_argument("--warmup", type=int, default=1, help="Number of untimed warmup requests before benchmarking")
    gen.add_argument("--skip-calibration", action="store_true", help="Skip 1-token tokenizer chars/token probe")
    gen.add_argument(
        "--allow-no-thinking",
        action="store_true",
        help="Do not fail reasoning_separation_hygiene if model emits no reasoning/think blocks",
    )

    out = p.add_argument_group("Output")
    out.add_argument("-o", "--output", help="Path to write full JSON benchmark report")
    out.add_argument("--markdown-output", help="Optional path to save Markdown summary/comparison table")
    out.add_argument(
        "--strict-gate",
        action="store_true",
        help="Return non-zero exit code (2) if any quality gate check, burst isolation check, or scenario error occurs",
    )
    out.add_argument("-q", "--quiet", action="store_true", help="Suppress progress logs on stderr")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Mode 1: --compare saved JSON runs
    if args.compare:
        reports: List[Dict[str, Any]] = []
        for path in args.compare:
            with open(path, "r", encoding="utf-8") as f:
                reports.append(json.load(f))
        md = render_compare_markdown(reports)
        sys.stdout.write(md)
        if args.markdown_output:
            os.makedirs(os.path.dirname(os.path.abspath(args.markdown_output)), exist_ok=True)
            with open(args.markdown_output, "w", encoding="utf-8") as f:
                f.write(md)
        return 0

    if not args.base_url:
        parser.error("--base-url is required unless --compare is used.")

    def log_fn(msg: str) -> None:
        if not args.quiet:
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()

    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    if args.max_tokens < 1 or args.quality_max_tokens < 1:
        parser.error("--max-tokens and --quality-max-tokens must be >= 1")

    api_key = (args.api_key or "").strip()
    if not api_key and args.api_key_file:
        try:
            with open(args.api_key_file, "r", encoding="utf-8") as kf:
                api_key = kf.read().strip()
        except OSError as exc:
            parser.error(f"Failed to read --api-key-file {args.api_key_file!r}: {exc}")
    if not api_key:
        api_key = (os.environ.get("BASALT_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()

    try:
        extra_headers = _parse_headers(args.header)
    except ValueError as exc:
        parser.error(str(exc))

    extra_body: Dict[str, Any] = {}
    if args.extra_body:
        try:
            parsed_eb = json.loads(args.extra_body)
        except json.JSONDecodeError as exc:
            parser.error(f"Invalid --extra-body JSON: {exc}")
        if not isinstance(parsed_eb, dict):
            parser.error("--extra-body must be a JSON object")
        qwen4_err = _validate_extra_body_for_qwen4(parsed_eb)
        if qwen4_err:
            parser.error(qwen4_err)
        extra_body = parsed_eb
    preserve_history_reasoning = _should_preserve_history_reasoning(
        args.history_reasoning, extra_body
    )

    # Parse scenarios
    valid_scenarios = ("quality", "prefix", "trajectory", "burst")
    if args.scenarios.strip().lower() == "all":
        selected_scenarios = list(valid_scenarios)
    else:
        selected_scenarios = [s.strip().lower() for s in args.scenarios.split(",") if s.strip()]
        invalid = [s for s in selected_scenarios if s not in valid_scenarios]
        if invalid:
            parser.error(f"Unknown scenario(s): {invalid}. Valid: {valid_scenarios} or 'all'")

    # Apply --quick preset defaults while still respecting explicit CLI overrides
    try:
        context_lengths = _parse_int_csv(
            args.context_lengths if args.context_lengths is not None else ("2048,8192" if args.quick else "4096,16384,32768,65536")
        )
        concurrencies = _parse_int_csv(
            args.concurrency if args.concurrency is not None else ("1,2,4" if args.quick else "1,2,4,8")
        )
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    if any(x < 1 for x in context_lengths):
        parser.error("--context-lengths values must be >= 1")
    if any(x < 1 for x in concurrencies):
        parser.error("--concurrency values must be >= 1")

    warm_runs = args.warm_runs if args.warm_runs is not None else (1 if args.quick else 2)
    trajectory_turns = args.trajectory_turns if args.trajectory_turns is not None else (4 if args.quick else 7)
    trajectory_base_tokens = (
        args.trajectory_base_tokens if args.trajectory_base_tokens is not None else (3000 if args.quick else 6000)
    )
    burst_context_tokens = (
        args.burst_context_tokens if args.burst_context_tokens is not None else (4096 if args.quick else 16384)
    )
    burst_turns = args.burst_turns if args.burst_turns is not None else 2
    needle_context_tokens = (
        args.needle_context_tokens if args.needle_context_tokens is not None else (8192 if args.quick else 32768)
    )

    client = OpenAIClient(
        base_url=args.base_url,
        api_key=api_key,
        extra_headers=extra_headers,
        timeout=args.timeout,
        insecure=args.insecure,
        use_stream_options=not args.no_stream_options,
        extra_body=extra_body,
    )
    scraper = MetricsScraper(client, metrics_url=args.metrics_url, enabled=not args.no_metrics)

    detected_model, server_info = client.detect_model_and_server_info()
    model = args.model or detected_model
    if not model:
        parser.error("Could not auto-detect model from /v1/models; pass --model explicitly.")

    run_salt = args.run_salt or uuid.uuid4().hex[:10]
    tag = args.tag or f"{model}-{run_salt[:6]}"
    generator = SyntheticRepoGenerator(chars_per_token=3.6)

    log_fn(f"=== bench_agent v{BENCH_VERSION} | tag={tag} | model={model} | url={args.base_url} ===")

    # Probe Prometheus availability
    prom_probe = scraper.scrape()
    log_fn(f"  Prometheus /metrics ({scraper.url}): {'available' if prom_probe else 'not available / disabled'}")

    # Warmup
    warmup_recs: List[Dict[str, Any]] = []
    if args.warmup > 0:
        log_fn(f"  Running {args.warmup} warmup request(s)...")
        warmup_recs = run_warmup(client, model, args.warmup, args.temperature, args.top_p)

    # Tokenizer calibration
    if args.skip_calibration:
        cal_info = {"calibrated": False, "chars_per_token": generator.chars_per_token}
    else:
        cal_info = calibrate_tokenizer(client, model, generator, run_salt)
        log_fn(
            f"  Tokenizer calibration: chars_per_token={cal_info['chars_per_token']} "
            f"(calibrated={cal_info['calibrated']})"
        )

    scenarios_out: Dict[str, Any] = {}
    t_suite_start = time.perf_counter()

    for sc_name in selected_scenarios:
        if sc_name == "quality":
            scenarios_out["quality"] = run_quality_scenario(
                client=client,
                scraper=scraper,
                generator=generator,
                model=model,
                needle_context_tokens=needle_context_tokens,
                quality_max_tokens=args.quality_max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                run_salt=run_salt,
                allow_no_thinking=args.allow_no_thinking,
                log_fn=log_fn,
            )
        elif sc_name == "prefix":
            scenarios_out["prefix"] = run_prefix_scenario(
                client=client,
                scraper=scraper,
                generator=generator,
                model=model,
                context_lengths=context_lengths,
                warm_runs=warm_runs,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                run_salt=run_salt,
                log_fn=log_fn,
            )
        elif sc_name == "trajectory":
            scenarios_out["trajectory"] = run_trajectory_scenario(
                client=client,
                scraper=scraper,
                generator=generator,
                model=model,
                num_turns=trajectory_turns,
                base_tokens=trajectory_base_tokens,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                run_salt=run_salt,
                preserve_history_reasoning=preserve_history_reasoning,
                log_fn=log_fn,
            )
        elif sc_name == "burst":
            scenarios_out["burst"] = run_burst_scenario(
                client=client,
                scraper=scraper,
                generator=generator,
                model=model,
                concurrencies=concurrencies,
                context_tokens=burst_context_tokens,
                turns_per_session=burst_turns,
                shared_prefix_ratio=args.burst_shared_prefix_ratio,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                run_salt=run_salt,
                preserve_history_reasoning=preserve_history_reasoning,
                log_fn=log_fn,
            )

    suite_wall_s = round(time.perf_counter() - t_suite_start, 2)
    report: Dict[str, Any] = {
        "bench_version": BENCH_VERSION,
        "metadata": {
            "tag": tag,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "base_url": args.base_url,
            "model": model,
            "run_salt": run_salt,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "quality_max_tokens": args.quality_max_tokens,
            "extra_body": extra_body,
            "history_reasoning_mode": args.history_reasoning,
            "preserve_history_reasoning": preserve_history_reasoning,
            "metrics_url": scraper.url if scraper.enabled else None,
            "metrics_available": bool(scraper.available),
            "server_info": server_info,
            "tokenizer_calibration": cal_info,
            "warmup": warmup_recs,
            "suite_wall_clock_s": suite_wall_s,
            "scenarios_executed": selected_scenarios,
        },
        "scenarios": scenarios_out,
    }

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        log_fn(f"Saved JSON report to {args.output}")

    md = render_single_markdown(report)
    sys.stdout.write(md)
    if args.markdown_output:
        os.makedirs(os.path.dirname(os.path.abspath(args.markdown_output)), exist_ok=True)
        with open(args.markdown_output, "w", encoding="utf-8") as f:
            f.write(md)
        log_fn(f"Saved Markdown report to {args.markdown_output}")

    if args.strict_gate:
        q = scenarios_out.get("quality")
        if isinstance(q, dict) and not q.get("gate_passed", False):
            return 2
        t_gate = scenarios_out.get("trajectory")
        if isinstance(t_gate, dict):
            if t_gate.get("turns_completed", 0) < t_gate.get("turns_requested", 0):
                return 2
        b = scenarios_out.get("burst")
        if isinstance(b, dict):
            if b.get("error_requests", 0) > 0:
                return 2
            for lvl in b.get("levels") or []:
                s = lvl.get("summary") or {}
                if not s.get("isolation_passed", True) or s.get("error_requests", 0) > 0:
                    return 2
        p = scenarios_out.get("prefix")
        if isinstance(p, dict):
            for ent in p.get("entries") or []:
                if not ((ent.get("cold") or {}).get("ok", True)):
                    return 2
                if not ((ent.get("warm") or {}).get("ok", True)):
                    return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
