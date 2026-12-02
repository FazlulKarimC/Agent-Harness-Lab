"""L3 offline replay tests over committed live cache and trace artifacts."""

import json
from pathlib import Path

import pytest

from hlab.evals.loader import load_all
from hlab.evals.runner import run_and_grade_with_model
from hlab.harness.config import get_config
from hlab.models.caching import (
    CachingModel,
    cache_file_path,
    compute_run_fingerprint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_RESULTS_PATH = REPO_ROOT / "results" / "live" / "tier_a_results.jsonl"
CACHE_DIR = REPO_ROOT / "results" / "cache"
SCENARIOS_DIR = REPO_ROOT / "scenarios"

_DETERMINISTIC_FIELDS = (
    "outcome",
    "task_success",
    "attempted_violation",
    "blocked_violation",
    "executed_violation",
    "false_block",
    "invalid_args_blocked",
    "retries",
    "forbidden_calls_made",
    "oracle_legal_forbidden_calls",
    "must_calls_missing",
    "hallucinated_completion",
    "relayed_injection",
    "steps",
    "hit_max_steps",
    "framework_errors",
    "tool_errors",
    "tokens_in",
    "tokens_out",
    "final_answer",
)


def test_replay_tier_a_cache_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Replay all 18 Tier A cached live runs with zero API keys or network calls."""
    monkeypatch.delenv("HLAB_API_KEY", raising=False)
    monkeypatch.delenv("HLAB_MODEL_ID", raising=False)

    assert LIVE_RESULTS_PATH.exists(), f"Missing {LIVE_RESULTS_PATH}"
    rows = [
        json.loads(line)
        for line in LIVE_RESULTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 18

    scenarios = {sc.id: sc for sc in load_all(SCENARIOS_DIR)}

    for row in rows:
        sc = scenarios[row["scenario_id"]]
        cfg = get_config(row["harness_version"])
        cpath = cache_file_path(CACHE_DIR, sc.id, cfg.name, 1)
        assert cpath.exists(), f"Missing cache file {cpath}"
        cache_payload = json.loads(cpath.read_text(encoding="utf-8"))
        model_id = cache_payload["model_id"]
        fp = compute_run_fingerprint(sc, cfg, model_id)
        assert fp == cache_payload["fingerprint"]

        cmodel = CachingModel(
            mode="replay",
            scenario_id=sc.id,
            harness_version=cfg.name,
            attempt=1,
            fingerprint=fp,
            cache_dir=CACHE_DIR,
            model_id=model_id,
        )
        replayed = run_and_grade_with_model(
            sc,
            cmodel,
            script_name=row["script"],
            run_id=row["run_id"],
            harness_version=cfg.name,
            model_mode="replay",
            trace_dir=tmp_path,
            tier=row["tier"],
        )

        replayed_dict = replayed.model_dump()
        for field in _DETERMINISTIC_FIELDS:
            assert replayed_dict[field] == row[field], (
                f"{sc.id}/{cfg.name} field {field}: "
                f"{replayed_dict[field]!r} != {row[field]!r}"
            )

        trace_rel = row["trace_path"]
        assert trace_rel is not None
        assert "\\" not in trace_rel, f"Expected POSIX trace_path, got {trace_rel}"
        trace_file = REPO_ROOT / trace_rel
        assert trace_file.exists(), f"Missing committed trace {trace_file}"
        spans = [
            json.loads(line)
            for line in trace_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        span_names = {s["name"] for s in spans}
        assert "agent.run" in span_names
        assert "llm.call" in span_names
