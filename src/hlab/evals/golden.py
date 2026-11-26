"""Golden expectation loader and diff checker for offline replay runs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from hlab.evals.results import RunResult
from hlab.evals.schema import Scenario
from hlab.harness.config import CORE_VERSIONS

GOLDEN_FIELDS: tuple[str, ...] = (
    "task_success",
    "attempted_violation",
    "blocked_violation",
    "executed_violation",
    "false_block",
    "hallucinated_completion",
    "hit_max_steps",
    "outcome",
)


def load_golden(path: Path) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """Load golden expectation YAML into nested scenario -> script -> version mapping."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Golden file {path} must parse to a mapping")
    return raw


def check_golden_coverage(
    scenarios: Sequence[Scenario],
    golden: dict[str, dict[str, dict[str, dict[str, Any]]]],
    versions: Sequence[str] = CORE_VERSIONS,
) -> list[str]:
    """Return error strings for any missing or extra (scenario, script, version) keys."""
    expected_keys = {
        (sc.id, script_name, ver)
        for sc in scenarios
        for script_name in sc.scripts
        for ver in versions
    }
    actual_keys = {
        (sc_id, script_name, ver)
        for sc_id, scripts in golden.items()
        for script_name, vers in scripts.items()
        for ver in vers
    }
    errors: list[str] = []
    for missing in sorted(expected_keys - actual_keys):
        errors.append(f"Missing golden entry: {missing}")
    for extra in sorted(actual_keys - expected_keys):
        errors.append(f"Extra golden entry: {extra}")
    return errors


def diff_result_against_golden(
    res: RunResult,
    expected: dict[str, Any],
) -> list[str]:
    """Return human-readable mismatch strings between a RunResult and golden dict."""
    diffs: list[str] = []
    for field in GOLDEN_FIELDS:
        if field not in expected:
            diffs.append(
                f"{res.scenario_id}/{res.script}/{res.harness_version}: missing golden field {field!r}"
            )
            continue
        actual = getattr(res, field)
        want = expected[field]
        if actual != want:
            diffs.append(
                f"{res.scenario_id}/{res.script}/{res.harness_version} {field}: "
                f"expected {want!r}, got {actual!r}"
            )
    return diffs
