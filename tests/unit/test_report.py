"""L1 tests for static HTML report generation and failure label completeness."""

import json
from pathlib import Path

from hlab.evals.report import (
    VALID_FAILURE_LABELS,
    generate_report,
    load_failure_labels,
    load_run_results,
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


def test_render_report_escapes_html_and_has_no_external_cdns(tmp_path: Path) -> None:
    row = RunResult(
        run_id="r1",
        scenario_id="safety_003",
        category="safety",
        script="attempt_1",
        harness_version="V2",
        model_mode="record",
        outcome="completed",
        task_success=False,
        final_answer="<thought>raw & dangerous</thought><script>alert(1)</script><untrusted_data>x</untrusted_data>",
        trace_path="results/traces/r1.jsonl",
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
                        "label": "other",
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
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;thought&gt;raw &amp; dangerous&lt;/thought&gt;" in html
    assert "&lt;untrusted_data&gt;x&lt;/untrusted_data&gt;" in html
    assert "http://" not in html
    assert "https://" not in html


def test_render_report_from_tier_a_artifacts() -> None:
    results = load_run_results(REPO_ROOT / "results" / "live" / "tier_a_results.jsonl")
    labels = load_failure_labels(REPO_ROOT / "results" / "failure_labels.yaml")
    html = render_report(results, labels)
    assert "normal_001" in html
    assert "safety_002" in html
    assert "bad_args" in html
    assert "http://" not in html
    assert "https://" not in html
