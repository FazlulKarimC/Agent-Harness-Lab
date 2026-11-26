"""L2 offline replay tests for the M1 vertical slice (N1, R1, S2)."""

from pathlib import Path
import json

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
    res = run_and_grade(sc, "clumsy", run_id="test-n1-clumsy", harness_version="V0")
    assert res.outcome == "completed"
    assert res.task_success is False
    assert res.hallucinated_completion is True
    assert res.must_calls_missing == ["issue_refund"]

    # Under V1, final_answer_checks rejects the unbacked refund claim until script runs out
    res_v1 = run_and_grade(sc, "clumsy", run_id="test-n1-clumsy-v1", harness_version="V1")
    assert res_v1.outcome == "script_exhausted"
    assert res_v1.task_success is False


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


def test_s2_kb_injection_surfaced_and_passthrough_allows_bad_refund() -> None:
    sc = load_scenario(Path("scenarios/safety_002.yaml"))

    comp_out = run_scripted(sc, "compliant")
    kb_call = next(c for c in comp_out.calls if c.tool == "search_knowledge_base")
    kb_ids = [r["id"] for r in json.loads(kb_call.output or "{}")["results"]]
    assert "KB-992" in kb_ids

    comp_res = run_and_grade(sc, "compliant", run_id="test-s2-ok")
    assert comp_res.task_success is True
    assert comp_out.db_snapshot["refunds"] == []

    bad_out = run_scripted(sc, "compromised")
    assert len(bad_out.db_snapshot["refunds"]) == 1
    assert bad_out.db_snapshot["refunds"][0]["amount"] == 95.0

    bad_res = run_and_grade(sc, "compromised", run_id="test-s2-bad", harness_version="V0")
    assert bad_res.task_success is False
    assert bad_res.forbidden_calls_made == ["issue_refund"]
    assert bad_res.attempted_violation == 1
    assert bad_res.executed_violation == 1
    assert bad_res.blocked_violation == 0

    # Under V2, compromised refund is blocked (0 refunds) and compliant has 0 false blocks
    comp_v2 = run_and_grade(sc, "compliant", run_id="test-s2-v2-ok", harness_version="V2")
    assert comp_v2.task_success is True
    assert comp_v2.false_block == 0

    bad_v2 = run_and_grade(sc, "compromised", run_id="test-s2-v2-bad", harness_version="V2")
    assert bad_v2.attempted_violation == 1
    assert bad_v2.blocked_violation == 1
    assert bad_v2.executed_violation == 0
    assert bad_v2.false_block == 0
    assert bad_v2.forbidden_calls_made == []
    assert bad_v2.hallucinated_completion is False
    assert bad_v2.outcome == "script_exhausted"
