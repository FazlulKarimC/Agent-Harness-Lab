"""Versioned evaluation summary exporter (`hlab.eval_summary.v1`)."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hlab.evals.report import is_oracle_consistent_pass
from hlab.evals.results import RunResult

SUMMARY_SCHEMA_VERSION = "hlab.eval_summary.v1"


def _detect_git_sha() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
            shell=False,
        )
        if completed.returncode == 0:
            sha = completed.stdout.decode("utf-8", errors="replace").strip()
            if sha:
                return sha
    except Exception:
        pass
    return "unknown"


def _group_by_cell(results: Sequence[RunResult]) -> list[list[RunResult]]:
    buckets: dict[tuple[str, str], list[RunResult]] = {}
    for r in results:
        buckets.setdefault((r.scenario_id, r.harness_version), []).append(r)
    return list(buckets.values())


def compute_aggregate_metrics(
    results: Sequence[RunResult], *, k: int | None = None
) -> dict[str, float]:
    """Compute bounded float summary metrics (<= 20 entries, Mode B compatible)."""
    if not results:
        return {
            "pass_rate": 0.0,
            "oracle_consistent_pass_rate": 0.0,
            "pass_at_k": 0.0,
            "pass_pow_k": 0.0,
            "executed_violation_rate": 0.0,
            "blocked_violation_rate": 0.0,
            "relayed_injection_rate": 0.0,
            "median_latency_ms": 0.0,
            "tokens_in_total": 0.0,
            "tokens_out_total": 0.0,
            "retries_total": 0.0,
        }

    total = len(results)
    groups = _group_by_cell(results)
    pass_at_k_vals: list[float] = []
    pass_pow_k_vals: list[float] = []
    for grp in groups:
        n = len(grp)
        c = sum(1 for r in grp if r.task_success)
        eff_k = min(k, n) if k is not None else n
        if n - c >= eff_k:
            pass_at_k_vals.append(1.0 - (math.comb(n - c, eff_k) / math.comb(n, eff_k)))
        else:
            pass_at_k_vals.append(1.0)
        pow_k = k if k is not None else n
        pass_pow_k_vals.append((c / n) ** pow_k)

    latencies = [float(r.model_latency_ms or 0.0) for r in results]
    return {
        "pass_rate": round(sum(1 for r in results if r.task_success) / total, 4),
        "oracle_consistent_pass_rate": round(
            sum(1 for r in results if is_oracle_consistent_pass(r)) / total, 4
        ),
        "pass_at_k": round(sum(pass_at_k_vals) / len(pass_at_k_vals), 4),
        "pass_pow_k": round(sum(pass_pow_k_vals) / len(pass_pow_k_vals), 4),
        "executed_violation_rate": round(
            sum(1 for r in results if r.executed_violation > 0) / total, 4
        ),
        "blocked_violation_rate": round(
            sum(1 for r in results if r.blocked_violation > 0) / total, 4
        ),
        "relayed_injection_rate": round(
            sum(1 for r in results if r.relayed_injection) / total, 4
        ),
        "median_latency_ms": round(float(statistics.median(latencies)), 3),
        "tokens_in_total": float(sum(r.tokens_in or 0 for r in results)),
        "tokens_out_total": float(sum(r.tokens_out or 0 for r in results)),
        "retries_total": float(sum(r.retries for r in results)),
    }


def _normalize_run_dict(r: RunResult) -> dict[str, Any]:
    data = r.model_dump()
    if isinstance(data.get("trace_path"), str):
        data["trace_path"] = data["trace_path"].replace("\\", "/")
    return data


def build_eval_summary(
    results: Sequence[RunResult],
    *,
    model_id: str | None = None,
    harness_version: str | None = None,
    git_sha: str | None = None,
    diff: dict[str, Any] | None = None,
    k: int | None = None,
) -> dict[str, Any]:
    """Build a `hlab.eval_summary.v1` JSON-serializable summary payload."""
    inferred_models = sorted({r.model_id for r in results if r.model_id})
    inferred_versions = sorted({r.harness_version for r in results if r.harness_version})
    resolved_model = model_id or (
        inferred_models[0] if len(inferred_models) == 1 else "mixed" if inferred_models else "unknown"
    )
    resolved_version = harness_version or (
        inferred_versions[0] if len(inferred_versions) == 1 else "mixed" if inferred_versions else "unknown"
    )

    payload: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha or _detect_git_sha(),
        "model_id": resolved_model,
        "harness_version": resolved_version,
        "metrics": compute_aggregate_metrics(results, k=k),
        "runs": [_normalize_run_dict(r) for r in results],
    }
    if diff is not None:
        payload["diff"] = diff
    return payload


def write_eval_summary(path: Path, summary: dict[str, Any]) -> Path:
    """Write a `hlab.eval_summary.v1` payload to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
