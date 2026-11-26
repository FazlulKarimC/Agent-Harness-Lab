"""Typer CLI entrypoint for Agent Harness Lab."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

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
