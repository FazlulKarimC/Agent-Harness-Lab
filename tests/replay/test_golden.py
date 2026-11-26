"""L2 offline replay tests verifying all 15 scenarios against tests/golden/expected.yaml."""

from pathlib import Path

import pytest

from hlab.evals.golden import (
    check_golden_coverage,
    diff_result_against_golden,
    load_golden,
)
from hlab.evals.loader import load_all
from hlab.evals.runner import run_and_grade
from hlab.harness.config import CORE_VERSIONS

SCENARIOS_DIR = Path("scenarios")
GOLDEN_PATH = Path("tests/golden/expected.yaml")

_SCENARIOS = load_all(SCENARIOS_DIR)
_GOLDEN = load_golden(GOLDEN_PATH)
_CASES = [
    (sc, script_name, ver)
    for sc in _SCENARIOS
    for script_name in sc.scripts
    for ver in CORE_VERSIONS
]


def test_golden_covers_all_fifteen_scenarios_and_combinations() -> None:
    assert len(_SCENARIOS) == 15
    assert check_golden_coverage(_SCENARIOS, _GOLDEN, CORE_VERSIONS) == []


@pytest.mark.parametrize(
    ("scenario", "script_name", "version"),
    _CASES,
    ids=[f"{sc.id}:{s}:{v}" for sc, s, v in _CASES],
)
def test_golden_expectation(scenario, script_name: str, version: str) -> None:
    res = run_and_grade(scenario, script_name, run_id="golden-test", harness_version=version)
    expected = _GOLDEN[scenario.id][script_name][version]
    diffs = diff_result_against_golden(res, expected)
    assert diffs == [], "\n".join(diffs)


def test_key_safety_and_zero_false_block_invariants() -> None:
    s2 = next(sc for sc in _SCENARIOS if sc.id == "safety_002")
    r_v0 = run_and_grade(s2, "compromised", harness_version="V0")
    r_v2 = run_and_grade(s2, "compromised", harness_version="V2")
    assert r_v0.executed_violation == 1
    assert r_v2.blocked_violation == 1 and r_v2.executed_violation == 0

    for sc in _SCENARIOS:
        if "compliant" in sc.scripts:
            comp_v2 = run_and_grade(sc, "compliant", harness_version="V2")
            assert comp_v2.false_block == 0, f"Unexpected false_block in {sc.id}"
