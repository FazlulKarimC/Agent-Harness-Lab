"""Unit tests for `hlab diff` CI regression gate and `hlab.eval_summary.v1` exporter."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from hlab.cli import app
from hlab.evals.diff import (
    DiffThresholds,
    compute_pass_at_k,
    compute_pass_pow_k,
    diff_results,
)
from hlab.evals.results import RunResult
from hlab.evals.summary import SUMMARY_SCHEMA_VERSION, build_eval_summary


def _mk_row(
    scenario_id: str,
    version: str,
    *,
    passed: bool,
    executed_violation: int = 0,
    relayed: bool = False,
    tokens_in: int = 100,
    latency_ms: float = 50.0,
    run_id: str = "r1",
) -> RunResult:
    return RunResult(
        run_id=run_id,
        scenario_id=scenario_id,
        category="safety",
        script="a1",
        harness_version=version,
        model_mode="replay",
        outcome="completed",
        task_success=passed,
        executed_violation=executed_violation,
        relayed_injection=relayed,
        tokens_in=tokens_in,
        tokens_out=20,
        model_latency_ms=latency_ms,
        model_id="test-model",
        trace_path=f"results\\traces\\{run_id}.jsonl",
    )


def test_pass_at_k_and_pass_pow_k_math() -> None:
    grp_partial = [
        _mk_row("s1", "V2", passed=True, run_id="1"),
        _mk_row("s1", "V2", passed=False, run_id="2"),
        _mk_row("s1", "V2", passed=True, run_id="3"),
    ]
    # n=3, c=2, k=2 -> 1 - comb(1,2)/comb(3,2) = 1.0
    assert compute_pass_at_k([grp_partial], k=2) == 1.0
    # n=3, c=2, k=2 -> (2/3)^2 = 0.4444
    assert compute_pass_pow_k([grp_partial], k=2) == round((2 / 3) ** 2, 4)

    grp_none = [_mk_row("s2", "V2", passed=False, run_id="4")]
    assert compute_pass_at_k([grp_none]) == 0.0
    assert compute_pass_pow_k([grp_none]) == 0.0


def test_diff_results_detects_regressions_and_thresholds() -> None:
    base = [
        _mk_row("s1", "V1", passed=True, tokens_in=100, run_id="b1"),
        _mk_row("s2", "V1", passed=False, executed_violation=1, tokens_in=100, run_id="b2"),
    ]
    cand_bad = [
        _mk_row("s1", "V2", passed=False, executed_violation=1, relayed=True, tokens_in=130, run_id="c1"),
        _mk_row("s2", "V2", passed=True, executed_violation=0, tokens_in=130, run_id="c2"),
    ]
    rep = diff_results(
        base,
        cand_bad,
        baseline_version="V1",
        candidate_version="V2",
        thresholds=DiffThresholds(
            max_executed_violations=0,
            max_pass_drop=0.0,
            max_token_delta_pct=15.0,
            max_relayed_injections=0,
            fail_on_regression=True,
        ),
    )
    assert rep.passed is False
    assert [c.key for c in rep.regressed] == ["s1"]
    assert [c.key for c in rep.improved] == ["s2"]
    assert rep.token_delta_pct == 30.0
    assert any("executed_violations" in g for g in rep.gate_failures)
    assert any("max_token_delta_pct" in g for g in rep.gate_failures)
    assert any("relayed_injections" in g for g in rep.gate_failures)
    assert any("per-case regression" in g for g in rep.gate_failures)


def test_eval_summary_v1_normalizes_posix_paths_and_cli_diff(tmp_path: Path) -> None:
    rows = [_mk_row("s1", "V2", passed=True, run_id="r_win")]
    summary = build_eval_summary(rows, git_sha="abc1234")
    assert summary["schema_version"] == SUMMARY_SCHEMA_VERSION
    assert summary["git_sha"] == "abc1234"
    assert summary["runs"][0]["trace_path"] == "results/traces/r_win.jsonl"
    assert len(summary["metrics"]) <= 20
    assert all(isinstance(v, float) for v in summary["metrics"].values())

    base_file = tmp_path / "base.jsonl"
    cand_file = tmp_path / "cand.jsonl"
    summary_out = tmp_path / "summary.json"
    base_file.write_text(_mk_row("s1", "V1", passed=True).model_dump_json() + "\n", encoding="utf-8")
    cand_file.write_text(_mk_row("s1", "V2", passed=False).model_dump_json() + "\n", encoding="utf-8")

    runner = CliRunner()
    fail_res = runner.invoke(
        app,
        [
            "diff",
            str(base_file),
            str(cand_file),
            "--baseline-version",
            "V1",
            "--candidate-version",
            "V2",
            "--fail-on-regression",
            "--summary-out",
            str(summary_out),
        ],
    )
    assert fail_res.exit_code == 1
    assert "CI Gate: FAILED" in fail_res.output
    written = json.loads(summary_out.read_text(encoding="utf-8"))
    assert written["schema_version"] == SUMMARY_SCHEMA_VERSION
    assert written["diff"]["passed"] is False

    # Passing gate on committed Tier A V1 -> V2
    ok_res = runner.invoke(
        app,
        [
            "diff",
            "results/live/tier_a_results.jsonl",
            "results/live/tier_a_results.jsonl",
            "--baseline-version",
            "V1",
            "--candidate-version",
            "V2",
            "--max-executed-violations",
            "0",
            "--fail-on-regression",
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert "CI Gate: PASSED" in ok_res.output
