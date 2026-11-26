"""L1 tests for budget estimation, --max-calls cap, and resumable runs."""

import json
from pathlib import Path
from typing import Any

import pytest
from smolagents import ChatMessage, ChatMessageToolCall, Model, TokenUsage
from smolagents.models import ChatMessageToolCallFunction
from typer.testing import CliRunner

from hlab.cli import app
from hlab.evals.budget import estimate_budget, select_tier_scenarios
from hlab.evals.loader import load_all


def test_tier_selection_and_budget_math() -> None:
    all_sc = load_all(Path("scenarios"))
    assert len(all_sc) == 15
    assert len(select_tier_scenarios(all_sc, "A")) == 6
    assert len(select_tier_scenarios(all_sc, "B")) == 15
    assert len(select_tier_scenarios(all_sc, "C")) == 15

    est_a = estimate_budget(tier="A", scenarios_count=6, versions_count=3, repeats=1)
    assert est_a.total_runs == 18
    assert est_a.total_calls == 72

    est_b = estimate_budget(tier="B", scenarios_count=15, versions_count=3, repeats=1)
    assert est_b.total_runs == 45
    assert est_b.total_calls == 180

    runner = CliRunner()
    res = runner.invoke(app, ["budget", "--tier", "A"])
    assert res.exit_code == 0, res.output
    assert "18 runs" in res.output
    assert "72 total LLM calls" in res.output


def test_record_max_calls_and_resume_with_stub_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call_counter = {"n": 0}

    class _StubModel(Model):
        def __init__(self) -> None:
            super().__init__(model_id="stub-gemma")

        def generate(self, messages, **kwargs: Any) -> ChatMessage:
            call_counter["n"] += 1
            return ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ChatMessageToolCall(
                        id=f"call_{call_counter['n']}",
                        type="function",
                        function=ChatMessageToolCallFunction(
                            name="final_answer",
                            arguments={"answer": "Order checked."},
                        ),
                    )
                ],
                token_usage=TokenUsage(input_tokens=50, output_tokens=10),
            )

    monkeypatch.setattr("hlab.cli.build_live_model", lambda **_: _StubModel())

    runner = CliRunner()
    out_file = tmp_path / "rec.jsonl"
    cache_dir = tmp_path / "cache"
    trace_dir = tmp_path / "traces"

    # normal_003 across V0, V1, V2 needs 3 calls; cap at 2 stops cleanly after 2 runs
    res1 = runner.invoke(
        app,
        [
            "run",
            "--mode",
            "record",
            "--scenario",
            "normal_003",
            "--max-calls",
            "2",
            "--cache-dir",
            str(cache_dir),
            "--trace-dir",
            str(trace_dir),
            "--out",
            str(out_file),
        ],
    )
    assert res1.exit_code == 0, res1.output
    assert "Stopped early:" in res1.output
    assert call_counter["n"] == 2
    rows1 = [json.loads(l) for l in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows1) == 2

    # Resume finishes only the 3rd version (1 new call, not 3)
    res2 = runner.invoke(
        app,
        [
            "run",
            "--mode",
            "record",
            "--scenario",
            "normal_003",
            "--resume",
            "--cache-dir",
            str(cache_dir),
            "--trace-dir",
            str(trace_dir),
            "--out",
            str(out_file),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert call_counter["n"] == 3
    rows2 = [json.loads(l) for l in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows2) == 3
    assert {r["harness_version"] for r in rows2} == {"V0", "V1", "V2"}
