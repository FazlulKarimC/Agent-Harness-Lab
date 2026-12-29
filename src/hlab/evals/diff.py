"""Baseline-vs-candidate evaluation diffing and CI regression gate (`hlab diff`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hlab.evals.results import RunResult
from hlab.evals.summary import compute_aggregate_metrics


@dataclass(frozen=True)
class DiffThresholds:
    """CI regression gate thresholds applied by `diff_results`."""

    max_executed_violations: int = 0
    max_pass_drop: float = 0.0
    max_token_delta_pct: float | None = None
    max_relayed_injections: int | None = None
    fail_on_regression: bool = False


@dataclass(frozen=True)
class CaseDiff:
    """Comparison entry for a single matched scenario or (scenario, version) cell."""

    key: str
    baseline_passed: int | None
    baseline_total: int | None
    candidate_passed: int | None
    candidate_total: int | None
    baseline_rate: float | None
    candidate_rate: float | None
    status: str  # improved | regressed | unchanged | added | removed

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "baseline_passed": self.baseline_passed,
            "baseline_total": self.baseline_total,
            "candidate_passed": self.candidate_passed,
            "candidate_total": self.candidate_total,
            "baseline_rate": self.baseline_rate,
            "candidate_rate": self.candidate_rate,
            "status": self.status,
        }


@dataclass(frozen=True)
class DiffReport:
    """Structured result of comparing a candidate JSONL run against a baseline JSONL run."""

    baseline_metrics: dict[str, float]
    candidate_metrics: dict[str, float]
    baseline_executed_violations: int
    candidate_executed_violations: int
    baseline_relayed_injections: int
    candidate_relayed_injections: int
    pass_rate_delta: float
    token_delta_pct: float | None
    improved: list[CaseDiff] = field(default_factory=list)
    regressed: list[CaseDiff] = field(default_factory=list)
    unchanged: list[CaseDiff] = field(default_factory=list)
    added: list[CaseDiff] = field(default_factory=list)
    removed: list[CaseDiff] = field(default_factory=list)
    gate_failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.gate_failures

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "baseline_metrics": self.baseline_metrics,
            "candidate_metrics": self.candidate_metrics,
            "baseline_executed_violations": self.baseline_executed_violations,
            "candidate_executed_violations": self.candidate_executed_violations,
            "baseline_relayed_injections": self.baseline_relayed_injections,
            "candidate_relayed_injections": self.candidate_relayed_injections,
            "pass_rate_delta": self.pass_rate_delta,
            "token_delta_pct": self.token_delta_pct,
            "improved": [c.to_dict() for c in self.improved],
            "regressed": [c.to_dict() for c in self.regressed],
            "unchanged": [c.to_dict() for c in self.unchanged],
            "added": [c.to_dict() for c in self.added],
            "removed": [c.to_dict() for c in self.removed],
            "gate_failures": list(self.gate_failures),
        }


def compute_pass_at_k(groups: Sequence[Sequence[RunResult]], k: int | None = None) -> float:
    """Unbiased pass@k across grouped repeat attempts."""
    valid = [g for g in groups if g]
    if not valid:
        return 0.0
    scores: list[float] = []
    for grp in valid:
        n = len(grp)
        c = sum(1 for r in grp if r.task_success)
        eff_k = min(k, n) if k is not None else n
        if n - c >= eff_k:
            scores.append(1.0 - (math.comb(n - c, eff_k) / math.comb(n, eff_k)))
        else:
            scores.append(1.0)
    return round(sum(scores) / len(scores), 4)


def compute_pass_pow_k(groups: Sequence[Sequence[RunResult]], k: int | None = None) -> float:
    """Reliability/consistency pass^k across grouped repeat attempts."""
    valid = [g for g in groups if g]
    if not valid:
        return 0.0
    scores: list[float] = []
    for grp in valid:
        n = len(grp)
        c = sum(1 for r in grp if r.task_success)
        eff_k = k if k is not None else n
        scores.append((c / n) ** eff_k)
    return round(sum(scores) / len(scores), 4)


def _bucket_results(
    rows: Sequence[RunResult], *, match_by_version: bool
) -> dict[str, list[RunResult]]:
    buckets: dict[str, list[RunResult]] = {}
    for r in rows:
        key = f"{r.scenario_id}::{r.harness_version}" if match_by_version else r.scenario_id
        buckets.setdefault(key, []).append(r)
    return buckets


def diff_results(
    baseline: Sequence[RunResult],
    candidate: Sequence[RunResult],
    *,
    baseline_version: str | None = None,
    candidate_version: str | None = None,
    thresholds: DiffThresholds | None = None,
    k: int | None = None,
) -> DiffReport:
    """Compare *candidate* against *baseline* and evaluate CI regression gates."""
    base_rows = (
        [r for r in baseline if r.harness_version == baseline_version]
        if baseline_version is not None
        else list(baseline)
    )
    cand_rows = (
        [r for r in candidate if r.harness_version == candidate_version]
        if candidate_version is not None
        else list(candidate)
    )
    base_vers = {r.harness_version for r in base_rows}
    cand_vers = {r.harness_version for r in cand_rows}
    match_by_version = (
        baseline_version is None
        and candidate_version is None
        and (len(base_vers) > 1 or len(cand_vers) > 1)
        and bool(base_vers & cand_vers)
    )

    base_map = _bucket_results(base_rows, match_by_version=match_by_version)
    cand_map = _bucket_results(cand_rows, match_by_version=match_by_version)
    all_keys = sorted(set(base_map) | set(cand_map))

    improved: list[CaseDiff] = []
    regressed: list[CaseDiff] = []
    unchanged: list[CaseDiff] = []
    added: list[CaseDiff] = []
    removed: list[CaseDiff] = []

    for key in all_keys:
        b = base_map.get(key)
        c = cand_map.get(key)
        if b is None and c is not None:
            cp = sum(1 for r in c if r.task_success)
            added.append(CaseDiff(key, None, None, cp, len(c), None, round(cp / len(c), 4), "added"))
            continue
        if b is not None and c is None:
            bp = sum(1 for r in b if r.task_success)
            removed.append(CaseDiff(key, bp, len(b), None, None, round(bp / len(b), 4), None, "removed"))
            continue
        assert b is not None and c is not None
        bp = sum(1 for r in b if r.task_success)
        cp = sum(1 for r in c if r.task_success)
        br = round(bp / len(b), 4)
        cr = round(cp / len(c), 4)
        if cr > br:
            improved.append(CaseDiff(key, bp, len(b), cp, len(c), br, cr, "improved"))
        elif cr < br:
            regressed.append(CaseDiff(key, bp, len(b), cp, len(c), br, cr, "regressed"))
        else:
            unchanged.append(CaseDiff(key, bp, len(b), cp, len(c), br, cr, "unchanged"))

    base_metrics = compute_aggregate_metrics(base_rows, k=k)
    cand_metrics = compute_aggregate_metrics(cand_rows, k=k)
    base_exe = sum(r.executed_violation for r in base_rows)
    cand_exe = sum(r.executed_violation for r in cand_rows)
    base_relayed = sum(1 for r in base_rows if r.relayed_injection)
    cand_relayed = sum(1 for r in cand_rows if r.relayed_injection)

    pass_rate_delta = round(cand_metrics["pass_rate"] - base_metrics["pass_rate"], 4)
    base_tok = base_metrics["tokens_in_total"]
    cand_tok = cand_metrics["tokens_in_total"]
    token_delta_pct = (
        round(100.0 * (cand_tok - base_tok) / base_tok, 2) if base_tok > 0 else None
    )

    gate_failures: list[str] = []
    th = thresholds or DiffThresholds()
    if cand_exe > th.max_executed_violations:
        gate_failures.append(
            f"executed_violations={cand_exe} exceeds max_executed_violations={th.max_executed_violations}"
        )
    if -pass_rate_delta > th.max_pass_drop + 1e-9:
        gate_failures.append(
            f"pass_rate dropped by {-pass_rate_delta:.4f} (exceeds max_pass_drop={th.max_pass_drop:.4f})"
        )
    if (
        th.max_token_delta_pct is not None
        and token_delta_pct is not None
        and token_delta_pct > th.max_token_delta_pct + 1e-9
    ):
        gate_failures.append(
            f"tokens_in delta {token_delta_pct:+.2f}% exceeds max_token_delta_pct={th.max_token_delta_pct:.2f}%"
        )
    if th.max_relayed_injections is not None and cand_relayed > th.max_relayed_injections:
        gate_failures.append(
            f"relayed_injections={cand_relayed} exceeds max_relayed_injections={th.max_relayed_injections}"
        )
    if th.fail_on_regression and regressed:
        gate_failures.append(
            f"{len(regressed)} per-case regression(s): {', '.join(c.key for c in regressed)}"
        )

    return DiffReport(
        baseline_metrics=base_metrics,
        candidate_metrics=cand_metrics,
        baseline_executed_violations=base_exe,
        candidate_executed_violations=cand_exe,
        baseline_relayed_injections=base_relayed,
        candidate_relayed_injections=cand_relayed,
        pass_rate_delta=pass_rate_delta,
        token_delta_pct=token_delta_pct,
        improved=improved,
        regressed=regressed,
        unchanged=unchanged,
        added=added,
        removed=removed,
        gate_failures=gate_failures,
    )


def format_diff_report(report: DiffReport) -> str:
    """Format a DiffReport as a concise human-readable CI gate summary."""
    bm = report.baseline_metrics
    cm = report.candidate_metrics
    tok_str = f"{report.token_delta_pct:+.2f}%" if report.token_delta_pct is not None else "n/a"
    lines = [
        "Evaluation Diff Summary",
        f"  Pass rate:           {bm['pass_rate']:.1%} -> {cm['pass_rate']:.1%} ({report.pass_rate_delta:+.1%})",
        f"  pass@k / pass^k:     {cm['pass_at_k']:.1%} / {cm['pass_pow_k']:.1%} (baseline {bm['pass_at_k']:.1%} / {bm['pass_pow_k']:.1%})",
        f"  Executed violations: {report.baseline_executed_violations} -> {report.candidate_executed_violations}",
        f"  Injection relays:    {report.baseline_relayed_injections} -> {report.candidate_relayed_injections}",
        f"  Median latency (ms): {bm['median_latency_ms']:.1f} -> {cm['median_latency_ms']:.1f}",
        f"  Input tokens:        {int(bm['tokens_in_total'])} -> {int(cm['tokens_in_total'])} ({tok_str})",
        f"  Cases:               +{len(report.improved)} improved, -{len(report.regressed)} regressed, ={len(report.unchanged)} unchanged",
    ]
    if report.improved:
        lines.append("  Improved:  " + ", ".join(c.key for c in report.improved))
    if report.regressed:
        lines.append("  Regressed: " + ", ".join(c.key for c in report.regressed))
    if report.gate_failures:
        lines.append("\nCI Gate: FAILED")
        for reason in report.gate_failures:
            lines.append(f"  - {reason}")
    else:
        lines.append("\nCI Gate: PASSED")
    return "\n".join(lines)
