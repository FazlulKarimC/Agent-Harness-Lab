"""YAML scenario loader with deterministic ordering and duplicate-ID checks."""

from __future__ import annotations

from pathlib import Path

import yaml

from hlab.evals.schema import Scenario


def load_scenario(path: Path) -> Scenario:
    """Load and validate a single scenario YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Scenario file {path} must parse to a mapping")
    return Scenario.model_validate(raw)


def load_all(
    scenarios_dir: Path,
    *,
    include_sandbox: bool = False,
    include_mcp: bool = False,
) -> list[Scenario]:
    """Load *.yaml scenario files sorted by filename, rejecting duplicate IDs."""
    paths = sorted(scenarios_dir.glob("*.yaml"))
    scenarios: list[Scenario] = []
    seen_ids: set[str] = set()
    for path in paths:
        sc = load_scenario(path)
        if sc.id in seen_ids:
            raise ValueError(f"Duplicate scenario id {sc.id!r} in {path}")
        seen_ids.add(sc.id)
        if sc.category == "sandbox" and not include_sandbox:
            continue
        if sc.category == "mcp" and not include_mcp:
            continue
        scenarios.append(sc)
    return scenarios
