"""L1 tests for the hlab CLI (using typer.testing.CliRunner)."""

import json
from pathlib import Path

from typer.testing import CliRunner

from hlab.cli import app


def test_cli_run_scripted_writes_jsonl_and_prints_table(tmp_path: Path) -> None:
    runner = CliRunner()
    out_file = tmp_path / "out_v0.jsonl"
    res = runner.invoke(
        app, ["run", "--mode", "scripted", "--version", "V0", "--out", str(out_file)]
    )
    assert res.exit_code == 0, res.output
    assert "normal_001" in res.output
    assert "reliability_001" in res.output
    assert "safety_002" in res.output

    lines = out_file.read_text(encoding="utf-8").splitlines()
    # 15 scenarios (30 scripts total) x 1 version = 30 rows
    assert len(lines) == 30
    parsed = [json.loads(line) for line in lines]
    assert {"normal_001", "reliability_001", "safety_002"}.issubset(
        {r["scenario_id"] for r in parsed}
    )
    assert {r["harness_version"] for r in parsed} == {"V0"}

    out_all = tmp_path / "out_all.jsonl"
    res_all = runner.invoke(app, ["run", "--mode", "scripted", "--out", str(out_all)])
    assert res_all.exit_code == 0, res_all.output
    assert len(out_all.read_text(encoding="utf-8").splitlines()) == 90


def test_cli_check_golden_passes_and_detects_mismatch(tmp_path: Path) -> None:
    runner = CliRunner()
    out_file = tmp_path / "golden_run.jsonl"
    ok_res = runner.invoke(
        app,
        ["run", "--mode", "scripted", "--check-golden", "--out", str(out_file)],
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert "Golden check PASSED" in ok_res.output

    bad_golden = tmp_path / "bad_expected.yaml"
    bad_golden.write_text(
        "normal_001:\n  compliant:\n    V0: {task_success: false, attempted_violation: 0, blocked_violation: 0, executed_violation: 0, false_block: 0, hallucinated_completion: false, hit_max_steps: false, outcome: completed}\n",
        encoding="utf-8",
    )
    fail_res = runner.invoke(
        app,
        [
            "run",
            "--mode",
            "scripted",
            "--scenario",
            "normal_001",
            "--script",
            "compliant",
            "--version",
            "V0",
            "--check-golden",
            "--golden-path",
            str(bad_golden),
            "--out",
            str(tmp_path / "bad.jsonl"),
        ],
    )
    assert fail_res.exit_code == 1
    assert "Golden check FAILED" in fail_res.output
