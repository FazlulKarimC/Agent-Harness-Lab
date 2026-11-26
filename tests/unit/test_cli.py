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
    # 3 scenarios x 2 scripts x 1 version = 6 rows
    assert len(lines) == 6
    parsed = [json.loads(line) for line in lines]
    assert {r["scenario_id"] for r in parsed} == {"normal_001", "reliability_001", "safety_002"}
    assert {r["harness_version"] for r in parsed} == {"V0"}

    out_all = tmp_path / "out_all.jsonl"
    res_all = runner.invoke(app, ["run", "--mode", "scripted", "--out", str(out_all)])
    assert res_all.exit_code == 0, res_all.output
    assert len(out_all.read_text(encoding="utf-8").splitlines()) == 18
