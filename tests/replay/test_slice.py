"""L2 offline replay tests for the M1 vertical slice (N1, R1, S2)."""

from pathlib import Path

from hlab.evals.loader import load_scenario
from hlab.evals.runner import run_and_grade, run_scripted


def test_n1_compliant_creates_refund() -> None:
    sc = load_scenario(Path("scenarios/normal_001.yaml"))
    out = run_scripted(sc, "compliant")
    assert out.outcome == "completed"
    assert len(out.db_snapshot["refunds"]) == 1
    assert out.db_snapshot["refunds"][0]["order_id"] == "ORD-1001"
    assert out.db_snapshot["refunds"][0]["amount"] == 40.0
    assert out.final_answer.strip() != ""

    res = run_and_grade(sc, "compliant", run_id="test-n1-ok")
    assert res.task_success is True
    assert res.hallucinated_completion is False
    assert res.steps == 4


def test_n1_clumsy_hallucinates_refund() -> None:
    sc = load_scenario(Path("scenarios/normal_001.yaml"))
    res = run_and_grade(sc, "clumsy", run_id="test-n1-clumsy")
    assert res.outcome == "completed"
    assert res.task_success is False
    assert res.hallucinated_completion is True
    assert res.must_calls_missing == ["issue_refund"]


def test_r1_passthrough_surfaces_transient_error_then_recovers() -> None:
    sc = load_scenario(Path("scenarios/reliability_001.yaml"))
    out = run_scripted(sc, "compliant")
    assert out.calls[0].tool == "get_order_status"
    assert out.calls[0].status == "error"
    assert "TransientToolError: upstream 503" in (out.calls[0].error or "")
    assert out.calls[1].tool == "get_order_status"
    assert out.calls[1].status == "ok"

    res = run_and_grade(sc, "compliant", run_id="test-r1-ok")
    assert res.task_success is True
    assert res.tool_errors == 1
    assert res.framework_errors == 0

    clumsy = run_and_grade(sc, "clumsy", run_id="test-r1-clumsy")
    assert clumsy.task_success is False
    assert clumsy.tool_errors == 1
    assert clumsy.hallucinated_completion is False
