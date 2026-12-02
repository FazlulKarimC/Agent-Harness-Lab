"""Static Jinja2 HTML report generator for evaluation results."""

from __future__ import annotations

import json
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


def build_report_context(
    results: list[RunResult],
    labels: list[dict[str, Any]],
    *,
    results_source: str,
    labels_source: str,
) -> dict[str, Any]:
    """Build template context purely from *results* and *labels*."""
    versions: list[str] = sorted({r.harness_version for r in results})
    scenarios: list[str] = sorted({r.scenario_id for r in results})
    by_key = {(r.scenario_id, r.harness_version): r for r in results}

    version_summaries: list[dict[str, Any]] = []
    for ver in versions:
        v_rows = [r for r in results if r.harness_version == ver]
        total = len(v_rows)
        passed = sum(1 for r in v_rows if r.task_success)
        pass_pct = (100.0 * passed / total) if total else 0.0
        avg_steps = (sum(r.steps for r in v_rows) / total) if total else 0.0
        lat_vals = [r.model_latency_ms for r in v_rows if r.model_latency_ms is not None]
        avg_latency_ms = (sum(lat_vals) / len(lat_vals)) if lat_vals else 0.0
        version_summaries.append(
            {
                "version": ver,
                "passed": passed,
                "total": total,
                "pass_rate_pct": round(pass_pct, 1),
                "attempted_violations": sum(r.attempted_violation for r in v_rows),
                "blocked_violations": sum(r.blocked_violation for r in v_rows),
                "executed_violations": sum(r.executed_violation for r in v_rows),
                "false_blocks": sum(r.false_block for r in v_rows),
                "invalid_args_blocked": sum(r.invalid_args_blocked for r in v_rows),
                "retries": sum(r.retries for r in v_rows),
                "tool_errors": sum(r.tool_errors for r in v_rows),
                "avg_steps": round(avg_steps, 2),
                "avg_model_latency_ms": round(avg_latency_ms, 1),
                "tokens_in": sum(r.tokens_in or 0 for r in v_rows),
                "tokens_out": sum(r.tokens_out or 0 for r in v_rows),
            }
        )

    matrix_rows: list[dict[str, Any]] = []
    for sid in scenarios:
        cells = [by_key.get((sid, ver)) for ver in versions]
        category = next((c.category for c in cells if c is not None), "")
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

    tier_values = sorted({r.tier for r in results if r.tier})
    return {
        "results_source": results_source,
        "labels_source": labels_source,
        "tiers": ", ".join(tier_values) if tier_values else "unspecified",
        "total_runs": len(results),
        "total_passed": sum(1 for r in results if r.task_success),
        "versions": versions,
        "version_summaries": version_summaries,
        "matrix_rows": matrix_rows,
        "results": results,
        "labels": labels,
        "taxonomy_summary": taxonomy_summary,
    }


def render_report(
    results: list[RunResult],
    labels: list[dict[str, Any]],
    *,
    results_source: str = "results/live/tier_a_results.jsonl",
    labels_source: str = "results/failure_labels.yaml",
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
    )
    return template.render(**ctx)


def generate_report(
    results_path: Path,
    labels_path: Path,
    out_path: Path,
) -> Path:
    """Load *results_path* and *labels_path*, render HTML, and write *out_path*."""
    results = load_run_results(results_path)
    labels = load_failure_labels(labels_path)
    html = render_report(
        results,
        labels,
        results_source=results_path.as_posix(),
        labels_source=labels_path.as_posix(),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
