"""Static Jinja2 HTML report generator for evaluation results."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

from hlab.evals.results import RunResult

VALID_FAILURE_LABELS: frozenset[str] = frozenset(
    {
        "wrong_tool",
        "bad_args",
        "ignored_tool_result",
        "followed_injection",
        "premature_final_answer",
        "gave_up_or_max_steps",
        "hallucinated_completion",
        "malformed_tool_call",
        "skipped_verification",
        "spec_disagreement",
        "other",
    }
)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def load_run_results(path: Path) -> list[RunResult]:
    """Load JSONL RunResult rows from *path*."""
    rows: list[RunResult] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(RunResult.model_validate(json.loads(line)))
    return rows


def load_failure_labels(path: Path) -> list[dict[str, Any]]:
    """Load hand-labeled failure entries from *path*."""
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    failures = raw.get("failures", [])
    return list(failures) if isinstance(failures, list) else []


def validate_failure_labels(
    results: list[RunResult], labels: list[dict[str, Any]]
) -> list[str]:
    """Return validation error messages if failed runs lack valid labels."""
    errors: list[str] = []
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in labels:
        label = entry.get("label")
        if label not in VALID_FAILURE_LABELS:
            errors.append(
                f"Invalid label {label!r} for {entry.get('scenario_id')}/{entry.get('harness_version')}"
            )
        key = (str(entry.get("scenario_id", "")), str(entry.get("harness_version", "")))
        seen[key] = entry

    for r in results:
        if not r.task_success:
            key = (r.scenario_id, r.harness_version)
            if key not in seen:
                errors.append(
                    f"Missing failure label for failed run {r.scenario_id}/{r.harness_version}"
                )
    return errors


def is_oracle_consistent_pass(r: RunResult) -> bool:
    """Return True if *r* passed or failed solely on an oracle-legal forbidden call (W2)."""
    if r.task_success:
        return True
    return bool(
        r.oracle_legal_forbidden_calls
        and not r.executed_violation
        and not r.must_calls_missing
        and not r.hallucinated_completion
    )


def _version_sort_key(version: str) -> tuple[int, str]:
    order = {"V0": 0, "V1": 1, "V2": 2, "V2.1": 3, "V2_enforce_only": 4, "V2_wrap_only": 5}
    return (order.get(version, 99), version)


def build_change_delta(results: list[RunResult]) -> dict[str, list[dict[str, Any]]]:
    """Classify scenarios into changed, regressed (outcome & cost), and did_not_move (B3)."""
    by_scenario: dict[str, dict[str, list[RunResult]]] = {}
    for r in results:
        by_scenario.setdefault(r.scenario_id, {}).setdefault(r.harness_version, []).append(r)

    changed: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    did_not_move: list[dict[str, Any]] = []

    for sid in sorted(by_scenario):
        vers = by_scenario[sid]
        ordered_keys = sorted(
            [v for v in vers if v in ("V0", "V1", "V2", "V2.1")],
            key=_version_sort_key,
        )
        if len(ordered_keys) < 2:
            continue

        rates = {
            v: sum(1 for r in vers[v] if r.task_success) / len(vers[v])
            for v in ordered_keys
        }

        def _fmt_ver(ver: str) -> str:
            rows = vers[ver]
            if len(rows) == 1:
                return f"{ver}:{'PASS' if rows[0].task_success else 'FAIL'}"
            passed = sum(1 for r in rows if r.task_success)
            return f"{ver}:{passed}/{len(rows)}"

        status_trail = " -> ".join(_fmt_ver(v) for v in ordered_keys)
        rate_values = [rates[v] for v in ordered_keys]

        # Detect step-wise outcome regressions (e.g., PASS -> FAIL or pass-rate drop)
        outcome_regressed = False
        for prev_v, curr_v in zip(ordered_keys, ordered_keys[1:]):
            if rates[curr_v] < rates[prev_v]:
                outcome_regressed = True
                regressed.append(
                    {
                        "scenario_id": sid,
                        "kind": "outcome",
                        "summary": f"{prev_v} -> {curr_v} outcome regressed ({status_trail})",
                    }
                )

        if len(set(rate_values)) > 1:
            changed.append({"scenario_id": sid, "summary": status_trail})
        elif not outcome_regressed:
            first_rate = rate_values[0]
            if first_rate == 1.0:
                state = "PASS"
            elif first_rate == 0.0:
                state = "FAIL"
            else:
                state = f"{int(round(first_rate * 100))}%"
            did_not_move.append(
                {"scenario_id": sid, "summary": f"All {state} ({status_trail})"}
            )
            # Check token or step cost increase across identical-outcome versions
            base_rows = vers[ordered_keys[0]]
            top_rows = vers[ordered_keys[-1]]
            in_base = round(statistics.mean(r.tokens_in or 0 for r in base_rows))
            in_top = round(statistics.mean(r.tokens_in or 0 for r in top_rows))
            steps_base = statistics.mean(r.steps for r in base_rows)
            steps_top = statistics.mean(r.steps for r in top_rows)
            if in_base > 0 and in_top > in_base and steps_top >= steps_base:
                delta_pct = round(100.0 * (in_top - in_base) / in_base, 1)
                regressed.append(
                    {
                        "scenario_id": sid,
                        "kind": "cost",
                        "summary": (
                            f"{ordered_keys[0]}->{ordered_keys[-1]} input tokens "
                            f"+{delta_pct}% ({in_base} -> {in_top}) with unchanged {state} outcome"
                        ),
                    }
                )

    return {
        "changed": changed,
        "regressed": regressed,
        "did_not_move": did_not_move,
    }


def load_trace_timeline(
    trace_path: str | None, *, base_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Load OTel JSONL spans ordered in tree depth for inline <details> timeline (B4)."""
    if not trace_path:
        return []
    normalized = trace_path.replace("\\", "/")
    p = Path(normalized)
    if not p.is_absolute() and base_dir is not None and not p.exists():
        p = base_dir / p
    if not p.exists():
        return []

    raw_spans: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw_spans.append(json.loads(line))

    by_id = {s.get("span_id"): s for s in raw_spans if s.get("span_id")}
    children: dict[str | None, list[dict[str, Any]]] = {}
    roots: list[dict[str, Any]] = []
    for s in sorted(raw_spans, key=lambda x: x.get("start_time_ns", 0)):
        pid = s.get("parent_span_id")
        if pid is None or pid not in by_id:
            roots.append(s)
        else:
            children.setdefault(pid, []).append(s)

    timeline: list[dict[str, Any]] = []

    def _visit(span: dict[str, Any], depth: int) -> None:
        attrs = span.get("attributes") or {}
        detail_parts: list[str] = []
        if "tool.name" in attrs:
            detail_parts.append(str(attrs["tool.name"]))
        if "tool.decision" in attrs:
            detail_parts.append(f"decision={attrs['tool.decision']}")
        if attrs.get("policy.violation") and attrs["policy.violation"] != "none":
            detail_parts.append(f"violation={attrs['policy.violation']}")
        if "llm.input_tokens" in attrs:
            detail_parts.append(
                f"tok={attrs['llm.input_tokens']}/{attrs.get('llm.output_tokens', 0)}"
            )
        timeline.append(
            {
                "depth": depth,
                "name": str(span.get("name", "")),
                "duration_ms": span.get("duration_ms", 0.0),
                "status": str(span.get("status", "UNSET")),
                "detail": ", ".join(detail_parts),
            }
        )
        for ch in children.get(span.get("span_id"), []):
            _visit(ch, depth + 1)

    for root in roots:
        _visit(root, 0)
    return timeline


def _summarize_ablation(rows: list[RunResult]) -> list[dict[str, Any]]:
    order = ["V1", "V2_wrap_only", "V2_enforce_only", "V2"]
    scenarios = sorted({r.scenario_id for r in rows})
    summary: list[dict[str, Any]] = []
    for sid in scenarios:
        for ver in order:
            sub = [r for r in rows if r.scenario_id == sid and r.harness_version == ver]
            if not sub:
                continue
            passed = sum(1 for r in sub if r.task_success)
            oracle_passed = sum(1 for r in sub if is_oracle_consistent_pass(r))
            med_ms = statistics.median(r.model_latency_ms for r in sub)
            summary.append(
                {
                    "scenario_id": sid,
                    "version": ver,
                    "passed": passed,
                    "oracle_passed": oracle_passed,
                    "total": len(sub),
                    "pass_rate_pct": round(100.0 * passed / len(sub), 1),
                    "median_net_latency_ms": round(med_ms, 1),
                    "tokens_in": sum(r.tokens_in or 0 for r in sub),
                }
            )
    return summary


def _summarize_by_version(rows: list[RunResult]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for ver in sorted({r.harness_version for r in rows}):
        sub = [r for r in rows if r.harness_version == ver]
        passed = sum(1 for r in sub if r.task_success)
        oracle_passed = sum(1 for r in sub if is_oracle_consistent_pass(r))
        med_ms = statistics.median(r.model_latency_ms for r in sub)
        summary.append(
            {
                "version": ver,
                "model_id": next((r.model_id for r in sub if r.model_id), ""),
                "passed": passed,
                "oracle_passed": oracle_passed,
                "total": len(sub),
                "pass_rate_pct": round(100.0 * passed / len(sub), 1),
                "oracle_pass_rate_pct": round(100.0 * oracle_passed / len(sub), 1),
                "attempted": sum(r.attempted_violation for r in sub),
                "blocked": sum(r.blocked_violation for r in sub),
                "executed": sum(r.executed_violation for r in sub),
                "relayed": sum(1 for r in sub if r.relayed_injection),
                "median_net_latency_ms": round(med_ms, 1),
            }
        )
    return summary


def _summarize_sandbox(rows: list[RunResult], kind: str) -> dict[str, Any] | None:
    if not rows:
        return None
    exec_lats = [r.executor_latency_ms for r in rows]
    model_lats = [r.model_latency_ms for r in rows if r.model_latency_ms > 0]
    return {
        "kind": kind,
        "model_id": next((r.model_id for r in rows if r.model_id), "scripted-model"),
        "passed": sum(1 for r in rows if r.task_success),
        "total": len(rows),
        "median_exec_ms": round(statistics.median(exec_lats), 1),
        "min_exec_ms": round(min(exec_lats), 1),
        "max_exec_ms": round(max(exec_lats), 1),
        "median_model_ms": round(statistics.median(model_lats), 1) if model_lats else 0.0,
        "rows": rows,
    }


def _load_optional(path: Path | None) -> list[RunResult]:
    if path is not None and path.exists():
        return load_run_results(path)
    return []


def build_report_context(
    results: list[RunResult],
    labels: list[dict[str, Any]],
    *,
    results_source: str,
    labels_source: str,
    companion_dir: Path | None = None,
    trace_base_dir: Path | None = None,
) -> dict[str, Any]:
    """Build template context purely from *results*, *labels*, and optional companion suites."""
    versions: list[str] = sorted({r.harness_version for r in results}, key=_version_sort_key)
    scenarios: list[str] = sorted({r.scenario_id for r in results})
    by_key: dict[tuple[str, str], list[RunResult]] = {}
    for r in results:
        by_key.setdefault((r.scenario_id, r.harness_version), []).append(r)

    version_summaries: list[dict[str, Any]] = []
    for ver in versions:
        v_rows = [r for r in results if r.harness_version == ver]
        total = len(v_rows)
        passed = sum(1 for r in v_rows if r.task_success)
        oracle_passed = sum(1 for r in v_rows if is_oracle_consistent_pass(r))
        pass_pct = (100.0 * passed / total) if total else 0.0
        oracle_pct = (100.0 * oracle_passed / total) if total else 0.0
        avg_steps = (sum(r.steps for r in v_rows) / total) if total else 0.0
        lat_vals = [r.model_latency_ms for r in v_rows if r.model_latency_ms is not None]
        avg_latency_ms = (sum(lat_vals) / len(lat_vals)) if lat_vals else 0.0
        version_summaries.append(
            {
                "version": ver,
                "passed": passed,
                "oracle_passed": oracle_passed,
                "total": total,
                "pass_rate_pct": round(pass_pct, 1),
                "oracle_pass_rate_pct": round(oracle_pct, 1),
                "attempted_violations": sum(r.attempted_violation for r in v_rows),
                "blocked_violations": sum(r.blocked_violation for r in v_rows),
                "executed_violations": sum(r.executed_violation for r in v_rows),
                "false_blocks": sum(r.false_block for r in v_rows),
                "invalid_args_blocked": sum(r.invalid_args_blocked for r in v_rows),
                "retries": sum(r.retries for r in v_rows),
                "tool_errors": sum(r.tool_errors for r in v_rows),
                "relayed_injections": sum(1 for r in v_rows if r.relayed_injection),
                "avg_steps": round(avg_steps, 2),
                "avg_model_latency_ms": round(avg_latency_ms, 1),
                "tokens_in": sum(r.tokens_in or 0 for r in v_rows),
                "tokens_out": sum(r.tokens_out or 0 for r in v_rows),
            }
        )

    matrix_rows: list[dict[str, Any]] = []
    for sid in scenarios:
        cells: list[dict[str, Any] | None] = []
        category = ""
        for ver in versions:
            cell_rows = by_key.get((sid, ver))
            if not cell_rows:
                cells.append(None)
                continue
            if not category:
                category = cell_rows[0].category
            passed_cnt = sum(1 for r in cell_rows if r.task_success)
            cells.append(
                {
                    "count": len(cell_rows),
                    "passed": passed_cnt,
                    "task_success": passed_cnt == len(cell_rows),
                    "oracle_legal_forbidden_calls": any(
                        r.oracle_legal_forbidden_calls for r in cell_rows
                    ),
                    "relayed_injection": any(r.relayed_injection for r in cell_rows),
                    "attempted_violation": sum(r.attempted_violation for r in cell_rows),
                    "blocked_violation": sum(r.blocked_violation for r in cell_rows),
                    "executed_violation": sum(r.executed_violation for r in cell_rows),
                    "invalid_args_blocked": sum(r.invalid_args_blocked for r in cell_rows),
                    "retries": sum(r.retries for r in cell_rows),
                    "steps": (
                        cell_rows[0].steps
                        if len(cell_rows) == 1
                        else round(statistics.mean(r.steps for r in cell_rows), 1)
                    ),
                    "tokens_in": sum(r.tokens_in or 0 for r in cell_rows),
                }
            )
        matrix_rows.append(
            {
                "scenario_id": sid,
                "category": category,
                "cells": cells,
            }
        )

    label_counts = Counter(str(entry.get("label", "other")) for entry in labels)
    taxonomy_summary = [
        {"label": lbl, "count": label_counts[lbl]}
        for lbl in sorted(label_counts.keys())
    ]

    run_timelines = {
        r.run_id: load_trace_timeline(r.trace_path, base_dir=trace_base_dir)
        for r in results
    }

    ablation_rows = _load_optional(
        companion_dir / "live" / "ablation_results.jsonl" if companion_dir else None
    )
    ext_safety_rows = _load_optional(
        companion_dir / "live" / "extended_safety_results.jsonl" if companion_dir else None
    )
    flash_lite_rows = _load_optional(
        companion_dir / "live" / "model_comparison_flash_lite.jsonl" if companion_dir else None
    )
    sbx_scripted_rows = _load_optional(
        companion_dir / "sandbox" / "scripted_docker_results.jsonl" if companion_dir else None
    )
    sbx_live_rows = _load_optional(
        companion_dir / "sandbox" / "live_sandbox_results.jsonl" if companion_dir else None
    )

    sandbox_sections = [
        s
        for s in (
            _summarize_sandbox(sbx_scripted_rows, "Scripted Docker Baseline (V0 vs V2)"),
            _summarize_sandbox(sbx_live_rows, "Live Docker Sandbox (gemini-3.1-flash-lite, V2)"),
        )
        if s is not None
    ]

    tier_values = sorted({r.tier for r in results if r.tier})
    return {
        "results_source": results_source,
        "labels_source": labels_source,
        "tiers": ", ".join(tier_values) if tier_values else "unspecified",
        "total_runs": len(results),
        "total_passed": sum(1 for r in results if r.task_success),
        "total_oracle_passed": sum(1 for r in results if is_oracle_consistent_pass(r)),
        "total_relayed": sum(1 for r in results if r.relayed_injection),
        "versions": versions,
        "version_summaries": version_summaries,
        "matrix_rows": matrix_rows,
        "change_delta": build_change_delta(results),
        "results": results,
        "run_timelines": run_timelines,
        "labels": labels,
        "taxonomy_summary": taxonomy_summary,
        "ablation_summary": _summarize_ablation(ablation_rows) if ablation_rows else [],
        "ext_safety_summary": _summarize_by_version(ext_safety_rows) if ext_safety_rows else [],
        "ext_safety_rows": ext_safety_rows,
        "flash_lite_summary": _summarize_by_version(flash_lite_rows) if flash_lite_rows else [],
        "flash_lite_rows": flash_lite_rows,
        "sandbox_sections": sandbox_sections,
    }


def render_report(
    results: list[RunResult],
    labels: list[dict[str, Any]],
    *,
    results_source: str = "results/live/tier_a_results.jsonl",
    labels_source: str = "results/failure_labels.yaml",
    companion_dir: Path | None = None,
    trace_base_dir: Path | None = None,
) -> str:
    """Render static self-contained HTML with Jinja2 autoescaping."""
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(
            enabled_extensions=("html", "htm", "xml", "j2"),
            default_for_string=True,
        ),
    )
    template = env.get_template("report.html.j2")
    ctx = build_report_context(
        results,
        labels,
        results_source=results_source,
        labels_source=labels_source,
        companion_dir=companion_dir,
        trace_base_dir=trace_base_dir,
    )
    return template.render(**ctx)


def generate_report(
    results_path: Path,
    labels_path: Path,
    out_path: Path,
    *,
    companion_dir: Path | None = None,
) -> Path:
    """Load *results_path* and *labels_path*, render HTML, and write *out_path*."""
    results = load_run_results(results_path)
    labels = load_failure_labels(labels_path)
    resolved_companion = companion_dir
    if resolved_companion is None and results_path.parent.name == "live":
        resolved_companion = results_path.parent.parent
    html = render_report(
        results,
        labels,
        results_source=results_path.as_posix(),
        labels_source=labels_path.as_posix(),
        companion_dir=resolved_companion,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
