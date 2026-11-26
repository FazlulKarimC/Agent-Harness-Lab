"""Typer CLI entrypoint for Agent Harness Lab."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from hlab.evals.golden import (
    check_golden_coverage,
    diff_result_against_golden,
    load_golden,
)
from hlab.evals.loader import load_all
from hlab.evals.results import RunResult
from hlab.evals.runner import run_and_grade
from hlab.evals.table import format_results_table
from hlab.harness.config import CORE_VERSIONS, get_config

app = typer.Typer(help="Agent Harness Lab evaluation CLI.")


@app.callback()
def main() -> None:
    """Run offline and live evaluations over harness configurations."""


@app.command()
def run(
    mode: str = typer.Option("scripted", "--mode", help="Execution mode (scripted)."),
    version: str = typer.Option(
        "all",
        "--version",
        help="Harness version (V0, V1, V2, V2_wrap_only, V2_enforce_only, or all).",
    ),
    scenario: Optional[list[str]] = typer.Option(
        None, "--scenario", help="Scenario id(s) to run (repeatable; default all)."
    ),
    script: Optional[str] = typer.Option(
        None, "--script", help="Script name to run (default all scripts in each scenario)."
    ),
    scenarios_dir: Path = typer.Option(
        Path("scenarios"), "--scenarios-dir", help="Directory containing scenario YAML files."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Output JSONL path (default results/scripted/<run_id>.jsonl)."
    ),
    check_golden: bool = typer.Option(
        False, "--check-golden", help="Compare results against expected golden YAML."
    ),
    golden_path: Path = typer.Option(
        Path("tests/golden/expected.yaml"),
        "--golden-path",
        help="Path to golden expectations YAML.",
    ),
) -> None:
    """Run scenarios through the real ToolCallingAgent and print a result table."""
    if mode != "scripted":
        raise typer.BadParameter("Only --mode scripted is supported in M2.", param_hint="--mode")

    if version == "all":
        versions = list(CORE_VERSIONS)
    else:
        try:
            get_config(version)
        except KeyError as exc:
            raise typer.BadParameter(str(exc), param_hint="--version") from exc
        versions = [version]

    all_scenarios = load_all(scenarios_dir)
    if scenario:
        wanted = set(scenario)
        selected = [sc for sc in all_scenarios if sc.id in wanted]
        missing = sorted(wanted - {sc.id for sc in selected})
        if missing:
            raise typer.BadParameter(f"Unknown scenario id(s): {', '.join(missing)}")
    else:
        selected = all_scenarios

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out if out is not None else Path("results") / "scripted" / f"{run_id}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[RunResult] = []
    for sc in selected:
        script_names = [script] if script is not None else list(sc.scripts.keys())
        for s_name in script_names:
            if s_name not in sc.scripts:
                continue
            for ver in versions:
                results.append(run_and_grade(sc, s_name, run_id=run_id, harness_version=ver))

    if not results:
        typer.echo("No matching scenario/script pairs found.")
        raise typer.Exit(code=1)

    with out_path.open("a", encoding="utf-8") as fh:
        for res in results:
            fh.write(res.model_dump_json() + "\n")

    typer.echo(format_results_table(results))
    typer.echo(f"\nWrote {len(results)} result(s) to {out_path}")

    if check_golden:
        golden = load_golden(golden_path)
        all_diffs: list[str] = []
        if not scenario and script is None and version == "all":
            all_diffs.extend(check_golden_coverage(all_scenarios, golden, versions))
        for res in results:
            expected = (
                golden.get(res.scenario_id, {})
                .get(res.script, {})
                .get(res.harness_version)
            )
            if expected is None:
                all_diffs.append(
                    f"Missing golden entry for {res.scenario_id}/{res.script}/{res.harness_version}"
                )
            else:
                all_diffs.extend(diff_result_against_golden(res, expected))
        if all_diffs:
            typer.echo("\nGolden check FAILED:")
            for line in all_diffs:
                typer.echo(f"  - {line}")
            raise typer.Exit(code=1)
        typer.echo(f"\nGolden check PASSED ({len(results)} runs matched {golden_path}).")
