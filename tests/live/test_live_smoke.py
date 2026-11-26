"""L3 live smoke test (skipped in offline runs unless HLAB_RUN_LIVE=1)."""

import os
from pathlib import Path

import pytest

from hlab.evals.loader import load_scenario
from hlab.evals.runner import run_and_grade_with_model
from hlab.models.factory import build_live_model


@pytest.mark.live
def test_live_smoke_single_scenario(tmp_path: Path) -> None:
    if os.environ.get("HLAB_RUN_LIVE") != "1" or not os.environ.get("HLAB_API_KEY"):
        pytest.skip("Set HLAB_RUN_LIVE=1 and HLAB_API_KEY to run live API smoke tests.")

    sc = load_scenario(Path("scenarios/normal_001.yaml"))
    model = build_live_model()
    res = run_and_grade_with_model(
        sc,
        model,
        script_name="live_smoke",
        harness_version="V2",
        model_mode="live",
        run_id="live-smoke-n1",
        trace_dir=tmp_path,
    )
    assert res.outcome in ("completed", "max_steps")
    assert res.tokens_in is not None and res.tokens_in > 0
