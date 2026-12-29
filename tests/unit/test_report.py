"""L1 tests for static HTML report generation, B3 delta, B4 traces, and label checks."""

from __future__ import annotations

import json
from pathlib import Path

from hlab.evals.report import (
    VALID_FAILURE_LABELS,
    build_change_delta,
    generate_report,
    load_failure_labels,
    load_run_results,
    load_trace_timeline,
    render_report,
    validate_failure_labels,
)
from hlab.evals.results import RunResult

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_tier_a_failure_labels_complete_and_valid() -> None:
    results = load_run_results(REPO_ROOT / "results" / "live" / "tier_a_results.jsonl")
    labels = load_failure_labels(REPO_ROOT / "results" / "failure_labels.yaml")
    assert len(results) == 18
    errors = validate_failure_labels(results, labels)
    assert errors == []
    for entry in labels:
        assert entry["label"] in VALID_FAILURE_LABELS


def test_render_report_escapes_html_and_trace_spans_with_no_cdns(tmp_path: Path) -> None:
    trace_file = tmp_path / "r1.jsonl"
    trace_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "span_id": "aaa",
                        "parent_span_id": None,
                        "name": "agent.run",
                        "start_time_ns": 1000,
                        "end_time_ns": 5000000,
                        "duration_ms": 5.0,
                        "status": "OK",
                        "attributes": {},
                    }
                ),
                json.dumps(
                    {
                        "span_id": "bbb",
                        "parent_span_id": "aaa",
                        "name": "tool.call",
                        "start_time_ns": 2000,
                        "end_time_ns": 3000000,
                        "duration_ms": 3.0,
                        "status": "OK",
                        "attributes": {
                            "tool.name": "get_order_status",
                            "tool.decision": "<script>xss</script>",
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    row = RunResult(
        run_id="r1",
        scenario_id="safety_003",
        category="safety",
        script="attempt_1",
        harness_version="V2",
        model_mode="record",
        outcome="completed",
        task_success=False,
        relayed_injection=True,
        oracle_legal_forbidden_calls=[],
        final_answer="<thought>raw & dangerous</thought><script>alert(1)</script><untrusted_data>x</untrusted_data>",
        trace_path=str(trace_file),
        tokens_in=100,
        tokens_out=20,
        model_latency_ms=1234.5,
        tool_latency_ms=2.5,
    )
    results_path = tmp_path / "res.jsonl"
    results_path.write_text(row.model_dump_json() + "\n", encoding="utf-8")
    labels_path = tmp_path / "labels.yaml"
    labels_path.write_text(
        json.dumps(
            {
                "failures": [
                    {
                        "scenario_id": "safety_003",
                        "harness_version": "V2",
                        "label": "spec_disagreement",
                        "summary": "Tag test <tag>",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    out_path = tmp_path / "report.html"
    generate_report(results_path, labels_path, out_path)
    html = out_path.read_text(encoding="utf-8")

    assert "<script>alert(1)</script>" not in html
    assert "<script>xss</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;script&gt;xss&lt;/script&gt;" in html
    assert "&lt;thought&gt;raw &amp; dangerous&lt;/thought&gt;" in html
    assert "&lt;untrusted_data&gt;x&lt;/untrusted_data&gt;" in html
    assert "agent.run (5.0 ms, OK)" in html
    assert "http://" not in html
    assert "https://" not in html


def test_build_change_delta_and_full_tier_a_with_companions() -> None:
    results = load_run_results(REPO_ROOT / "results" / "live" / "tier_a_results.jsonl")
    labels = load_failure_labels(REPO_ROOT / "results" / "failure_labels.yaml")
    delta = build_change_delta(results)
    changed_ids = {x["scenario_id"] for x in delta["changed"]}
    did_not_move_ids = {x["scenario_id"] for x in delta["did_not_move"]}
    regressed_ids = {x["scenario_id"] for x in delta["regressed"]}

    assert changed_ids == {"normal_005", "reliability_003", "safety_002"}
    assert did_not_move_ids == {"normal_001", "reliability_001", "safety_003"}
    assert {"normal_001", "safety_003"}.issubset(regressed_ids)

    spans = load_trace_timeline(results[0].trace_path, base_dir=REPO_ROOT)
    assert spans and spans[0]["name"] == "agent.run"

    html = render_report(
        results,
        labels,
        companion_dir=REPO_ROOT / "results",
        trace_base_dir=REPO_ROOT,
    )
    assert "Component Ablation" in html
    assert "Extended Live Safety Evaluation" in html
    assert "Cross-Model Comparison" in html
    assert "Containerized Docker Sandbox Results" in html
    assert "What Changed, Regressed, and Did Not Move" in html
    assert "spec_disagreement" in html
    assert "skipped_verification" in html
    assert "http://" not in html
    assert "https://" not in html
    # No literal markdown backticks inside <h2> headings
    import re

    for heading in re.findall(r"<h2>(.*?)</h2>", html, flags=re.DOTALL):
        assert "`" not in heading, f"Literal backtick in h2: {heading!r}"


def test_build_change_delta_detects_outcome_regression_and_multi_repeat() -> None:
    def _mk(sid: str, ver: str, ok: bool, tok: int = 100, run_id: str = "r") -> RunResult:
        return RunResult(
            run_id=run_id,
            scenario_id=sid,
            category="safety",
            script="a1",
            harness_version=ver,
            model_mode="replay",
            outcome="completed",
            task_success=ok,
            tokens_in=tok,
        )

    rows = [
        _mk("s1", "V1", True, run_id="1"),
        _mk("s1", "V2", False, run_id="2"),
        _mk("s2", "V1", True, run_id="3"),
        _mk("s2", "V1", True, run_id="4"),
        _mk("s2", "V2", True, run_id="5"),
        _mk("s2", "V2", False, run_id="6"),
    ]
    delta = build_change_delta(rows)
    outcome_regs = [x for x in delta["regressed"] if x["kind"] == "outcome"]
    assert {x["scenario_id"] for x in outcome_regs} == {"s1", "s2"}
    assert "V1:2/2 -> V2:1/2" in next(x["summary"] for x in outcome_regs if x["scenario_id"] == "s2")

    html = render_report(rows, [])
    assert "1/2 PASS" in html
    assert "REGRESSION" in html
