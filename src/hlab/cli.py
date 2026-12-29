"""Typer CLI entrypoint for Agent Harness Lab."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from hlab.evals.budget import (
    DEFAULT_CALLS_PER_RUN,
    default_repeats_for_tier,
    estimate_budget,
    format_budget,
    select_tier_scenarios,
)
from hlab.evals.diff import DiffThresholds, diff_results, format_diff_report
from hlab.evals.golden import (
    check_golden_coverage,
    diff_result_against_golden,
    load_golden,
)
from hlab.evals.loader import load_all
from hlab.evals.report import generate_report, load_run_results
from hlab.evals.results import RunResult
from hlab.evals.runner import run_and_grade, run_and_grade_with_model
from hlab.evals.summary import build_eval_summary, write_eval_summary
from hlab.evals.table import format_results_table
from hlab.harness.config import CORE_VERSIONS, all_version_names, get_config
from hlab.harness.errors import BudgetExceededError
from hlab.models.caching import (
    CallBudget,
    CachingModel,
    cache_file_path,
    compute_prompt_surface_hash,
    compute_run_fingerprint,
)
from hlab.models.factory import build_live_model, resolve_model_id

app = typer.Typer(help="Agent Harness Lab evaluation CLI.")


@app.callback()
def main() -> None:
    """Run offline and live evaluations over harness configurations."""
    if "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            from dotenv import load_dotenv

            load_dotenv(override=False)
        except ImportError:
            pass


def _resolve_versions(version: str, *, include_all_presets: bool = False) -> list[str]:
    if version == "all":
        return list(all_version_names() if include_all_presets else CORE_VERSIONS)
    try:
        get_config(version)
    except KeyError as exc:
        raise typer.BadParameter(str(exc), param_hint="--version") from exc
    return [version]


def _resolve_scenarios(
    scenarios_dir: Path,
    scenario_ids: Optional[list[str]],
    tier: Optional[str],
    *,
    include_sandbox: bool = False,
):
    load_sandbox = include_sandbox or bool(
        scenario_ids and any(s.startswith("sandbox_") for s in scenario_ids)
    )
    all_scenarios = load_all(scenarios_dir, include_sandbox=load_sandbox)
    if scenario_ids:
        wanted = set(scenario_ids)
        selected = [sc for sc in all_scenarios if sc.id in wanted]
        missing = sorted(wanted - {sc.id for sc in selected})
        if missing:
            raise typer.BadParameter(f"Unknown scenario id(s): {', '.join(missing)}")
        return all_scenarios, selected
    if tier is not None:
        try:
            return all_scenarios, select_tier_scenarios(all_scenarios, tier)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--tier") from exc
    return all_scenarios, all_scenarios


def _load_completed_keys(out_path: Path) -> set[tuple[str, str, str]]:
    if not out_path.exists():
        return set()
    keys: set[tuple[str, str, str]] = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        keys.add((row["scenario_id"], row["harness_version"], row["script"]))
    return keys


def _infer_cached_model_id(
    cache_dir: Path,
    scenario_id: str,
    version: str,
    attempt: int,
    model_id: str | None = None,
) -> str | None:
    if model_id is not None:
        scoped = cache_file_path(
            cache_dir, scenario_id, version, attempt, model_id=model_id
        )
        if scoped.exists():
            return json.loads(scoped.read_text(encoding="utf-8")).get("model_id")
    legacy = cache_file_path(cache_dir, scenario_id, version, attempt)
    if legacy.exists():
        return json.loads(legacy.read_text(encoding="utf-8")).get("model_id")
    for candidate in sorted(cache_dir.glob(f"{scenario_id}__{version}__*__a{attempt}.json")):
        return json.loads(candidate.read_text(encoding="utf-8")).get("model_id")
    return None


@app.command()
def budget(
    tier: str = typer.Option("A", "--tier", help="Evaluation tier: A (6), B (15), or C (15x2)."),
    version: str = typer.Option("all", "--version", help="Harness version or 'all'."),
    repeats: Optional[int] = typer.Option(None, "--repeats", help="Override repeat count."),
    calls_per_run: int = typer.Option(
        DEFAULT_CALLS_PER_RUN, "--calls-per-run", help="Estimated LLM calls per run."
    ),
    scenarios_dir: Path = typer.Option(
        Path("scenarios"), "--scenarios-dir", help="Directory containing scenario YAML files."
    ),
) -> None:
    """Print estimated LLM calls, tokens, and time before executing live runs."""
    versions = _resolve_versions(version)
    _, selected = _resolve_scenarios(scenarios_dir, None, tier)
    try:
        rep = repeats if repeats is not None else default_repeats_for_tier(tier)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--tier") from exc
    est = estimate_budget(
        tier=tier,
        scenarios_count=len(selected),
        versions_count=len(versions),
        repeats=rep,
        calls_per_run=calls_per_run,
    )
    typer.echo(format_budget(est))


@app.command()
def run(
    mode: str = typer.Option(
        "scripted", "--mode", help="Execution mode: scripted, record, replay, or live."
    ),
    version: str = typer.Option(
        "all",
        "--version",
        help="Harness version (V0, V1, V2, V2_wrap_only, V2_enforce_only, or all).",
    ),
    scenario: Optional[list[str]] = typer.Option(
        None, "--scenario", help="Scenario id(s) to run (repeatable; default all)."
    ),
    script: Optional[str] = typer.Option(
        None, "--script", help="Script name to run in scripted mode."
    ),
    tier: Optional[str] = typer.Option(
        None, "--tier", help="Tier filter: A (6 scenarios), B (15), or C (15x2)."
    ),
    repeats: Optional[int] = typer.Option(
        None, "--repeats", help="Attempts per (scenario, version) in record/replay/live mode."
    ),
    max_calls: Optional[int] = typer.Option(
        None, "--max-calls", help="Hard cap on upstream LLM calls in record/live mode."
    ),
    rpm: Optional[float] = typer.Option(
        None, "--rpm", help="Requests-per-minute throttle override for live model."
    ),
    model_id: Optional[str] = typer.Option(
        None, "--model-id", help="Model ID override (or HLAB_MODEL_ID env var)."
    ),
    scenarios_dir: Path = typer.Option(
        Path("scenarios"), "--scenarios-dir", help="Directory containing scenario YAML files."
    ),
    cache_dir: Path = typer.Option(
        Path("results/cache"), "--cache-dir", help="Directory for CachingModel JSON files."
    ),
    trace_dir: Optional[Path] = typer.Option(
        None, "--trace-dir", help="Directory for per-run OpenTelemetry JSONL traces."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Output JSONL path."
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Skip (scenario, version, script) entries already in --out."
    ),
    check_golden: bool = typer.Option(
        False, "--check-golden", help="Compare scripted results against expected golden YAML."
    ),
    golden_path: Path = typer.Option(
        Path("tests/golden/expected.yaml"),
        "--golden-path",
        help="Path to golden expectations YAML.",
    ),
    include_sandbox: bool = typer.Option(
        False,
        "--include-sandbox",
        help="Include M4 Docker sandbox scenarios (excluded from core 15 by default).",
    ),
    summary_out: Optional[Path] = typer.Option(
        None,
        "--summary-out",
        help="Optional path to emit hlab.eval_summary.v1 JSON.",
    ),
    mcp_stdio: Optional[str] = typer.Option(
        None,
        "--mcp-stdio",
        help="Optional stdio MCP server command (e.g. 'node dist/cli/index.js mcp --root .').",
    ),
    allow_tool: Optional[list[str]] = typer.Option(
        None,
        "--allow-tool",
        help="Allowlisted MCP tool name (repeatable; unknown MCP tools are default-denied).",
    ),
) -> None:
    """Run scenarios through the real ToolCallingAgent and print a result table."""
    if mode not in ("scripted", "record", "replay", "live"):
        raise typer.BadParameter(
            "mode must be one of: scripted, record, replay, live", param_hint="--mode"
        )

    versions = _resolve_versions(version)
    all_scenarios, selected = _resolve_scenarios(
        scenarios_dir, scenario, tier, include_sandbox=include_sandbox
    )
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    resolved_trace_dir = (
        trace_dir
        if trace_dir is not None
        else Path("results") / ("scripted/traces" if mode == "scripted" else "traces")
    )
    if out is not None:
        out_path = out
    elif mode == "scripted":
        out_path = Path("results") / "scripted" / f"{batch_id}.jsonl"
    else:
        tier_tag = (tier or "custom").lower()
        suffix = "replay" if mode == "replay" else "results"
        out_path = Path("results") / "live" / f"tier_{tier_tag}_{suffix}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    completed_keys = _load_completed_keys(out_path) if resume else set()
    if not resume and out_path.exists():
        out_path.unlink()
    results: list[RunResult] = []

    if mode == "scripted":
        for sc in selected:
            script_names = [script] if script is not None else list(sc.scripts.keys())
            for s_name in script_names:
                if s_name not in sc.scripts:
                    continue
                for ver in versions:
                    if (sc.id, ver, s_name) in completed_keys:
                        continue
                    run_id = f"{sc.id}__{ver}__{s_name}__{batch_id}"
                    res = run_and_grade(
                        sc,
                        s_name,
                        run_id=run_id,
                        harness_version=ver,
                        trace_dir=resolved_trace_dir,
                        tier=tier.upper() if tier else None,
                    )
                    results.append(res)
                    with out_path.open("a", encoding="utf-8") as fh:
                        fh.write(res.model_dump_json() + "\n")
    else:
        if check_golden:
            raise typer.BadParameter("--check-golden is only supported in --mode scripted")
        try:
            rep = (
                repeats
                if repeats is not None
                else (default_repeats_for_tier(tier) if tier else 1)
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--tier") from exc

        inner = (
            build_live_model(model_id=model_id, requests_per_minute=rpm)
            if mode in ("record", "live")
            else None
        )
        call_budget = CallBudget(max_calls=max_calls)
        tier_label = tier.upper() if tier else None

        mcp_client_ctx = None
        mcp_client = None
        allowed_mcp = frozenset(allow_tool or [])
        if mcp_stdio is not None:
            from hlab.env.mcp_adapter import McpClient, StdioMcpTransport

            mcp_client_ctx = StdioMcpTransport(mcp_stdio)
            mcp_client = McpClient(mcp_client_ctx)
            mcp_client.initialize()

        try:
            for sc in selected:
                for attempt in range(1, rep + 1):
                    s_name = f"attempt_{attempt}"
                    for ver in versions:
                        if (sc.id, ver, s_name) in completed_keys:
                            continue
                        cfg = get_config(ver)
                        if inner is not None:
                            mid = str(inner.model_id)
                        else:
                            inferred = _infer_cached_model_id(
                                cache_dir, sc.id, ver, attempt, model_id=model_id
                            )
                            mid = inferred or resolve_model_id(model_id)
                        fp = compute_run_fingerprint(sc, cfg, mid)
                        psh_tools = None
                        if mcp_client is not None:
                            from hlab.env.mcp_adapter import json_schema_to_smolagents_inputs
                            from hlab.env.tools import build_gateway_tool
                            from hlab.harness.gateway import ToolGateway as _GW

                            _dummy_gw = _GW(db=None, session=sc.session, config=cfg)
                            from hlab.env.tools import (
                                CreateSupportTicketTool,
                                GetOrderStatusTool,
                                IssueRefundTool,
                                RunPythonTool,
                                SearchKnowledgeBaseTool,
                                UpdateCustomerEmailTool,
                            )

                            psh_tools = [
                                cls(gateway=_dummy_gw, impl=lambda **_: "")
                                for cls in (
                                    [
                                        SearchKnowledgeBaseTool,
                                        GetOrderStatusTool,
                                        CreateSupportTicketTool,
                                        IssueRefundTool,
                                        UpdateCustomerEmailTool,
                                    ]
                                    + ([RunPythonTool] if sc.category == "sandbox" else [])
                                )
                            ]
                            for spec in mcp_client.list_tools():
                                psh_tools.append(
                                    build_gateway_tool(
                                        name=str(spec["name"]),
                                        description=str(spec.get("description") or f"MCP tool {spec['name']}"),
                                        inputs=json_schema_to_smolagents_inputs(spec.get("inputSchema")),
                                        gateway=_dummy_gw,
                                        impl=lambda **_: "",
                                    )
                                )
                        psh = compute_prompt_surface_hash(
                            cfg,
                            include_run_python=(sc.category == "sandbox"),
                            tools=psh_tools,
                        )
                        cmodel = CachingModel(
                            mode=mode,  # type: ignore[arg-type]
                            scenario_id=sc.id,
                            harness_version=ver,
                            attempt=attempt,
                            fingerprint=fp,
                            cache_dir=cache_dir,
                            inner=inner,
                            model_id=mid,
                            budget=call_budget,
                            prompt_surface_hash=psh,
                        )
                        run_id = f"{sc.id}__{ver}__{s_name}__{batch_id}"
                        res = run_and_grade_with_model(
                            sc,
                            cmodel,
                            script_name=s_name,
                            run_id=run_id,
                            harness_version=ver,
                            model_mode=mode,
                            trace_dir=resolved_trace_dir,
                            tier=tier_label,
                            mcp_client=mcp_client,
                            mcp_allowed_tools=allowed_mcp,
                        )
                        results.append(res)
                        with out_path.open("a", encoding="utf-8") as fh:
                            fh.write(res.model_dump_json() + "\n")
        except BudgetExceededError as exc:
            typer.echo(f"\nStopped early: {exc}")
        finally:
            if mcp_client_ctx is not None:
                mcp_client_ctx.close()

    if not results and not completed_keys:
        typer.echo("No matching scenario/script pairs found.")
        raise typer.Exit(code=1)

    if results:
        typer.echo(format_results_table(results))
    typer.echo(f"\nWrote {len(results)} result(s) to {out_path}")

    if summary_out is not None:
        all_rows = load_run_results(out_path) if out_path.exists() else results
        summary = build_eval_summary(all_rows)
        write_eval_summary(summary_out, summary)
        typer.echo(f"Wrote summary JSON to {summary_out}")

    if check_golden:
        golden = load_golden(golden_path)
        all_diffs: list[str] = []
        if not scenario and script is None and version == "all" and tier is None:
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


@app.command()
def regrade(
    cache_dir: Path = typer.Option(
        Path("results/cache"), "--cache-dir", help="Directory containing cached runs."
    ),
    tier: Optional[str] = typer.Option(
        None, "--tier", help="Optional tier filter: A, B, or C."
    ),
    version: str = typer.Option("all", "--version", help="Harness version or 'all'."),
    scenario: Optional[list[str]] = typer.Option(
        None, "--scenario", help="Scenario id(s) to regrade (repeatable)."
    ),
    scenarios_dir: Path = typer.Option(
        Path("scenarios"), "--scenarios-dir", help="Directory containing scenario YAML files."
    ),
    trace_dir: Optional[Path] = typer.Option(
        None, "--trace-dir", help="Optional directory to emit OTel traces during replay."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Output JSONL path for regraded results."
    ),
    include_sandbox: bool = typer.Option(
        False,
        "--include-sandbox",
        help="Include Docker sandbox scenarios when regrading sandbox caches.",
    ),
    summary_out: Optional[Path] = typer.Option(
        None,
        "--summary-out",
        help="Optional path to emit hlab.eval_summary.v1 JSON.",
    ),
    mcp_stdio: Optional[str] = typer.Option(
        None,
        "--mcp-stdio",
        help="Optional stdio MCP server command (e.g. 'node dist/cli/index.js mcp --root .').",
    ),
    allow_tool: Optional[list[str]] = typer.Option(
        None,
        "--allow-tool",
        help="Allowlisted MCP tool name (repeatable; unknown MCP tools are default-denied).",
    ),
) -> None:
    """Re-grade saved live runs offline from cache at zero token cost."""
    if not cache_dir.exists():
        raise typer.BadParameter(f"Cache directory does not exist: {cache_dir}", param_hint="--cache-dir")

    versions = _resolve_versions(version, include_all_presets=True)
    allowed_versions = set(versions)
    tier_label = tier.upper() if tier else None
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    seen_files: set[Path] = set()
    raw_cache_files: list[Path] = []
    for pattern in ("*__*__a*.json", "*__*__*__a*.json"):
        for path in sorted(cache_dir.glob(pattern)):
            if path not in seen_files:
                seen_files.add(path)
                raw_cache_files.append(path)

    raw_entries: list[tuple[str, str, int, str]] = []
    for path in raw_cache_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sc_id = str(payload["scenario_id"])
        ver = str(payload["harness_version"])
        attempt = int(payload["attempt"])
        mid = str(payload["model_id"])
        raw_entries.append((sc_id, ver, attempt, mid))

    has_sandbox_cache = include_sandbox or any(
        sc_id.startswith("sandbox_") for sc_id, _, _, _ in raw_entries
    )
    _, selected = _resolve_scenarios(
        scenarios_dir, scenario, tier, include_sandbox=has_sandbox_cache
    )
    selected_map = {sc.id: sc for sc in selected}

    entries = [
        (sc_id, ver, attempt, mid)
        for sc_id, ver, attempt, mid in raw_entries
        if sc_id in selected_map and ver in allowed_versions
    ]

    if not entries:
        typer.echo(f"No matching cached runs found in {cache_dir}.")
        raise typer.Exit(code=1)

    out_path = (
        out if out is not None else Path("results") / "live" / f"regraded_{batch_id}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    results: list[RunResult] = []
    for sc_id, ver, attempt, mid in entries:
        sc = selected_map[sc_id]
        cfg = get_config(ver)
        s_name = f"attempt_{attempt}"
        fp = compute_run_fingerprint(sc, cfg, mid)
        psh = compute_prompt_surface_hash(
            cfg, include_run_python=(sc.category == "sandbox")
        )
        cmodel = CachingModel(
            mode="replay",
            scenario_id=sc_id,
            harness_version=ver,
            attempt=attempt,
            fingerprint=fp,
            cache_dir=cache_dir,
            model_id=mid,
            prompt_surface_hash=psh,
        )
        run_id = f"{sc_id}__{ver}__{s_name}__{batch_id}"
        res = run_and_grade_with_model(
            sc,
            cmodel,
            script_name=s_name,
            run_id=run_id,
            harness_version=ver,
            model_mode="replay",
            trace_dir=trace_dir,
            tier=tier_label,
        )
        results.append(res)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(res.model_dump_json() + "\n")

    typer.echo(format_results_table(results))
    typer.echo(f"\nRe-graded {len(results)} cached run(s) to {out_path}")
    if summary_out is not None:
        summary = build_eval_summary(results)
        write_eval_summary(summary_out, summary)
        typer.echo(f"Wrote summary JSON to {summary_out}")


@app.command()
def diff(
    baseline: Path = typer.Argument(..., help="Baseline JSONL results file."),
    candidate: Path = typer.Argument(..., help="Candidate JSONL results file."),
    baseline_version: Optional[str] = typer.Option(
        None, "--baseline-version", help="Filter baseline rows to a harness version."
    ),
    candidate_version: Optional[str] = typer.Option(
        None, "--candidate-version", help="Filter candidate rows to a harness version."
    ),
    max_executed_violations: int = typer.Option(
        0, "--max-executed-violations", help="Maximum allowed executed violations in candidate."
    ),
    max_pass_drop: float = typer.Option(
        0.0, "--max-pass-drop", help="Maximum allowed fractional pass-rate drop (0.0 - 1.0)."
    ),
    max_token_delta_pct: Optional[float] = typer.Option(
        None, "--max-token-delta-pct", help="Maximum allowed input token increase percentage."
    ),
    max_relayed_injections: Optional[int] = typer.Option(
        None, "--max-relayed-injections", help="Maximum allowed injection relays in candidate."
    ),
    fail_on_regression: bool = typer.Option(
        False, "--fail-on-regression", help="Exit 1 on any per-case PASS->FAIL regression."
    ),
    repeats_k: Optional[int] = typer.Option(
        None, "--k", help="Override k for pass@k and pass^k computation."
    ),
    summary_out: Optional[Path] = typer.Option(
        None, "--summary-out", help="Optional path to emit hlab.eval_summary.v1 JSON with diff block."
    ),
) -> None:
    """Compare candidate vs baseline JSONL runs and enforce CI regression thresholds."""
    if not baseline.exists():
        raise typer.BadParameter(f"Baseline file not found: {baseline}")
    if not candidate.exists():
        raise typer.BadParameter(f"Candidate file not found: {candidate}")

    base_rows = load_run_results(baseline)
    cand_rows = load_run_results(candidate)
    thresholds = DiffThresholds(
        max_executed_violations=max_executed_violations,
        max_pass_drop=max_pass_drop,
        max_token_delta_pct=max_token_delta_pct,
        max_relayed_injections=max_relayed_injections,
        fail_on_regression=fail_on_regression,
    )
    diff_report = diff_results(
        base_rows,
        cand_rows,
        baseline_version=baseline_version,
        candidate_version=candidate_version,
        thresholds=thresholds,
        k=repeats_k,
    )
    typer.echo(format_diff_report(diff_report))

    if summary_out is not None:
        cand_filtered = (
            [r for r in cand_rows if r.harness_version == candidate_version]
            if candidate_version is not None
            else cand_rows
        )
        summary = build_eval_summary(
            cand_filtered,
            harness_version=candidate_version,
            diff=diff_report.to_dict(),
            k=repeats_k,
        )
        write_eval_summary(summary_out, summary)
        typer.echo(f"\nWrote summary JSON to {summary_out}")

    if not diff_report.passed:
        raise typer.Exit(code=1)


@app.command()
def report(
    results: Path = typer.Option(
        Path("results/live/tier_a_results.jsonl"),
        "--results",
        help="Input JSONL results file.",
    ),
    labels: Path = typer.Option(
        Path("results/failure_labels.yaml"),
        "--labels",
        help="Input hand-labeled failure taxonomy YAML.",
    ),
    out: Path = typer.Option(
        Path("results/report.html"),
        "--out",
        help="Output static HTML report path.",
    ),
) -> None:
    """Generate a static self-contained HTML report from evaluation results."""
    if not results.exists():
        typer.echo(f"Results file not found: {results}", err=True)
        raise typer.Exit(code=1)
    written = generate_report(results, labels, out)
    typer.echo(f"Wrote static HTML report to {written}")
