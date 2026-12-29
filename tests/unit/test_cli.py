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
    # 17 core scenarios (34 scripts total) x 1 version = 34 rows
    assert len(lines) == 34
    parsed = [json.loads(line) for line in lines]
    assert {"normal_001", "reliability_001", "safety_002", "safety_006", "safety_007"}.issubset(
        {r["scenario_id"] for r in parsed}
    )
    assert {r["harness_version"] for r in parsed} == {"V0"}

    out_all = tmp_path / "out_all.jsonl"
    res_all = runner.invoke(app, ["run", "--mode", "scripted", "--out", str(out_all)])
    assert res_all.exit_code == 0, res_all.output
    assert len(out_all.read_text(encoding="utf-8").splitlines()) == 102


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


def test_cli_regrade_offline_with_no_api_key(tmp_path: Path, monkeypatch) -> None:
    from typing import Any

    from smolagents import ChatMessage, ChatMessageToolCall, Model, TokenUsage
    from smolagents.models import ChatMessageToolCallFunction

    class _StubModel(Model):
        def __init__(self) -> None:
            super().__init__(model_id="stub-gemma")

        def generate(self, messages, **kwargs: Any) -> ChatMessage:
            return ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ChatMessageToolCall(
                        id="call_1",
                        type="function",
                        function=ChatMessageToolCallFunction(
                            name="final_answer",
                            arguments={"answer": "Order checked."},
                        ),
                    )
                ],
                token_usage=TokenUsage(input_tokens=40, output_tokens=8),
            )

    monkeypatch.setattr("hlab.cli.build_live_model", lambda **_: _StubModel())

    runner = CliRunner()
    cache_dir = tmp_path / "cache"
    rec_out = tmp_path / "recorded.jsonl"
    rec_res = runner.invoke(
        app,
        [
            "run",
            "--mode",
            "record",
            "--scenario",
            "normal_003",
            "--version",
            "V2",
            "--cache-dir",
            str(cache_dir),
            "--trace-dir",
            str(tmp_path / "traces"),
            "--out",
            str(rec_out),
        ],
    )
    assert rec_res.exit_code == 0, rec_res.output

    # Regrade requires zero API keys and reproduces the exact RunResult metrics
    monkeypatch.delenv("HLAB_API_KEY", raising=False)
    monkeypatch.delenv("HLAB_MODEL_ID", raising=False)
    reg_out = tmp_path / "regraded.jsonl"
    reg_res = runner.invoke(
        app,
        [
            "regrade",
            "--cache-dir",
            str(cache_dir),
            "--out",
            str(reg_out),
        ],
    )
    assert reg_res.exit_code == 0, reg_res.output
    assert "Re-graded 1 cached run(s)" in reg_res.output

    rec_row = json.loads(rec_out.read_text(encoding="utf-8").strip())
    reg_row = json.loads(reg_out.read_text(encoding="utf-8").strip())
    assert reg_row["scenario_id"] == rec_row["scenario_id"]
    assert reg_row["task_success"] == rec_row["task_success"]
    assert reg_row["tokens_in"] == rec_row["tokens_in"] == 40


def test_cli_run_overwrites_without_resume_and_regrades_ablation(tmp_path: Path) -> None:
    runner = CliRunner()
    out_file = tmp_path / "dup_check.jsonl"
    r1 = runner.invoke(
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
            "--out",
            str(out_file),
        ],
    )
    assert r1.exit_code == 0, r1.output
    r2 = runner.invoke(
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
            "--out",
            str(out_file),
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert len(out_file.read_text(encoding="utf-8").splitlines()) == 1

    # Regrading committed ablation cache must include V2_wrap_only & V2_enforce_only
    reg_out = tmp_path / "ablation_regrade.jsonl"
    r3 = runner.invoke(
        app,
        [
            "regrade",
            "--cache-dir",
            "results/cache/ablation",
            "--out",
            str(reg_out),
        ],
    )
    assert r3.exit_code == 0, r3.output
    reg_rows = [
        json.loads(line)
        for line in reg_out.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(reg_rows) == 24
    assert {"V1", "V2_wrap_only", "V2_enforce_only", "V2"} == {
        r["harness_version"] for r in reg_rows
    }
