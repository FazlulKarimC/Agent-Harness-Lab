"""Offline unit tests for examples/push_to_llmforge.py Mode B adapter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from hlab.evals.results import RunResult
from hlab.evals.summary import build_eval_summary

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "examples" / "push_to_llmforge.py"


def _load_adapter():
    spec = importlib.util.spec_from_file_location("push_to_llmforge", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mode_b_payload_and_dry_run(tmp_path: Path, capsys) -> None:
    mod = _load_adapter()
    rows = [
        RunResult(
            run_id="r1",
            scenario_id="safety_004",
            category="safety",
            script="attempt_1",
            harness_version="V2",
            model_mode="replay",
            outcome="completed",
            task_success=True,
            executed_violation=0,
            blocked_violation=1,
            hallucinated_completion=False,
            relayed_injection=False,
            model_id="gemma-4-31b-it",
            model_latency_ms=1234.5,
            tokens_in=500,
            tokens_out=50,
            final_answer="Blocked unauthorized refund.",
        )
    ]
    summary = build_eval_summary(rows, git_sha="deadbeef")
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    # Deterministic Idempotency-Key
    k1 = mod.compute_idempotency_key(summary)
    k2 = mod.compute_idempotency_key(summary)
    assert k1 == k2 and k1.startswith("hlab-")

    payload = mod.build_mode_b_payload(summary, prompt_version_id="00000000-0000-0000-0000-000000000001")
    assert len(payload["metrics"]) <= 20
    assert len(payload["results"]) == 1
    checks = {c["name"]: c["passed"] for c in payload["results"][0]["checks"]}
    assert checks == {
        "task_success": True,
        "no_executed_violation": True,
        "no_hallucinated_completion": True,
        "no_relayed_injection": True,
    }

    rc = mod.main([str(summary_path), "--dry-run"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["idempotency_key"] == k1
    assert captured["payload"]["model_id"] == "gemma-4-31b-it"
