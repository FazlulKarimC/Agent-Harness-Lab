"""L3 offline replay tests over committed live cache and trace artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hlab.evals.loader import load_all
from hlab.evals.runner import run_and_grade_with_model
from hlab.harness.config import get_config
from hlab.models.caching import (
    CachingModel,
    cache_file_path,
    compute_prompt_surface_hash,
    compute_run_fingerprint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_DIR = REPO_ROOT / "results" / "live"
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


def _assert_replay_suite(
    results_path: Path,
    cache_dir: Path,
    expected_count: int,
    *,
    check_prompt_surface: bool,
    tmp_path: Path,
) -> None:
    assert results_path.exists(), f"Missing {results_path}"
    rows = [
        json.loads(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == expected_count
    scenarios = {sc.id: sc for sc in load_all(SCENARIOS_DIR)}

    for idx, row in enumerate(rows):
        sc = scenarios[row["scenario_id"]]
        cfg = get_config(row["harness_version"])
        script_name = row["script"]
        attempt = int(script_name.split("_")[-1])
        cpath = cache_file_path(
            cache_dir, sc.id, cfg.name, attempt, model_id=row.get("model_id")
        )
        if not cpath.exists():
            cpath = cache_file_path(cache_dir, sc.id, cfg.name, attempt)
        assert cpath.exists(), f"Missing cache file {cpath}"
        cache_payload = json.loads(cpath.read_text(encoding="utf-8"))
        model_id = cache_payload["model_id"]
        fp = compute_run_fingerprint(sc, cfg, model_id)
        assert fp == cache_payload["fingerprint"]

        psh = (
            compute_prompt_surface_hash(cfg, include_run_python=(sc.category == "sandbox"))
            if check_prompt_surface
            else None
        )
        if check_prompt_surface:
            assert cache_payload.get("prompt_surface_hash") == psh

        cmodel = CachingModel(
            mode="replay",
            scenario_id=sc.id,
            harness_version=cfg.name,
            attempt=attempt,
            fingerprint=fp,
            cache_dir=cache_dir,
            model_id=model_id,
            prompt_surface_hash=psh,
        )
        replayed = run_and_grade_with_model(
            sc,
            cmodel,
            script_name=script_name,
            run_id=row["run_id"],
            harness_version=cfg.name,
            model_mode="replay",
            trace_dir=tmp_path / f"t_{idx}",
            tier=row["tier"],
        )

        replayed_dict = replayed.model_dump()
        for field in _DETERMINISTIC_FIELDS:
            assert replayed_dict[field] == row[field], (
                f"{results_path.name} {sc.id}/{cfg.name}/{script_name} field {field}: "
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


def test_replay_tier_a_cache_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Replay all 18 Tier A cached live runs with zero API keys or network calls."""
    monkeypatch.delenv("HLAB_API_KEY", raising=False)
    monkeypatch.delenv("HLAB_MODEL_ID", raising=False)
    _assert_replay_suite(
        LIVE_DIR / "tier_a_results.jsonl",
        REPO_ROOT / "results" / "cache",
        18,
        check_prompt_surface=False,
        tmp_path=tmp_path,
    )


def test_replay_ablation_extended_safety_and_flash_lite_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Replay B1 (24), W5 (9), and B6 (12) cached runs verifying prompt_surface_hash offline."""
    monkeypatch.delenv("HLAB_API_KEY", raising=False)
    monkeypatch.delenv("HLAB_MODEL_ID", raising=False)

    _assert_replay_suite(
        LIVE_DIR / "ablation_results.jsonl",
        REPO_ROOT / "results" / "cache" / "ablation",
        24,
        check_prompt_surface=True,
        tmp_path=tmp_path / "b1",
    )
    _assert_replay_suite(
        LIVE_DIR / "extended_safety_results.jsonl",
        REPO_ROOT / "results" / "cache" / "extended_safety",
        9,
        check_prompt_surface=True,
        tmp_path=tmp_path / "w5",
    )
    _assert_replay_suite(
        LIVE_DIR / "model_comparison_flash_lite.jsonl",
        REPO_ROOT / "results" / "cache" / "flash_lite",
        12,
        check_prompt_surface=True,
        tmp_path=tmp_path / "b6",
    )


def test_replay_v2_1_flash_lite_35_safety_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Replay all 36 gemini-3.5-flash-lite (safety_003/006/007, V0-V2.1, 3x) runs offline."""
    monkeypatch.delenv("HLAB_API_KEY", raising=False)
    monkeypatch.delenv("HLAB_MODEL_ID", raising=False)
    _assert_replay_suite(
        LIVE_DIR / "v2_1_flash_lite_safety.jsonl",
        REPO_ROOT / "results" / "cache" / "flash_lite_35",
        36,
        check_prompt_surface=True,
        tmp_path=tmp_path / "fl35",
    )
