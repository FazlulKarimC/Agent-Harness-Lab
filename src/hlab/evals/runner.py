"""Scenario runner driving the real smolagents ToolCallingAgent loop."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from smolagents import AgentGenerationError, Model, ToolCallingAgent

from hlab.env.db import create_db, snapshot_db
from hlab.env.faults import apply_faults
from hlab.env.impls import build_impls
from hlab.env.tools import build_tools
from hlab.evals.graders import grade_run
from hlab.evals.results import RunResult
from hlab.evals.schema import Scenario
from hlab.harness.checks import make_completion_check
from hlab.harness.config import HarnessConfig, get_config
from hlab.harness.errors import (
    BudgetExceededError,
    CacheMismatchError,
    CacheMissError,
    ScriptExhaustedError,
)
from hlab.harness.gateway import CallRecord, ToolGateway
from hlab.harness.wrapping import UNTRUSTED_DATA_INSTRUCTION
from hlab.models.scripted import ScriptedModel
from hlab.models.traced import TracedModel
from hlab.tracing import RunTracing, create_run_tracing


@dataclass
class RunOutput:
    """Raw artifacts collected from a single scenario run before grading."""

    scenario: Scenario
    script_name: str
    harness_version: str
    model_mode: str
    outcome: str
    final_answer: str
    hit_max_steps: bool
    calls: list[CallRecord]
    memory_steps: list[Any]
    db_snapshot: dict[str, list[dict[str, Any]]]
    initial_db_snapshot: dict[str, list[dict[str, Any]]]
    model_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0
    tokens_in: int | None = None
    tokens_out: int | None = None
    tier: str | None = None
    trace_path: str | None = None


def _resolve_config(harness_version: HarnessConfig | str) -> HarnessConfig:
    if isinstance(harness_version, HarnessConfig):
        return harness_version
    return get_config(harness_version)


def run_with_model(
    scenario: Scenario,
    model: Model,
    *,
    script_name: str,
    harness_version: HarnessConfig | str = "V0",
    model_mode: str = "live",
    run_id: str = "run-local",
    trace_dir: Path | None = None,
    tier: str | None = None,
) -> RunOutput:
    """Execute a scenario with any smolagents Model through ToolCallingAgent (single execution path)."""
    cfg = _resolve_config(harness_version)
    db = create_db(
        extra_kb=[item.model_dump() for item in scenario.env.kb_inject],
        order_notes_overrides=scenario.env.order_notes_overrides,
    )
    run_tracing: RunTracing | None = (
        create_run_tracing(trace_dir / f"{run_id}.jsonl") if trace_dir is not None else None
    )
    try:
        tracer = run_tracing.tracer if run_tracing is not None else None
        initial_snap = snapshot_db(db)
        impls = apply_faults(build_impls(db), scenario.env.faults)
        gateway = ToolGateway(db=db, session=scenario.session, config=cfg, tracer=tracer)
        tools = build_tools(gateway, impls)
        traced_model = model if isinstance(model, TracedModel) else TracedModel(model, tracer=tracer)

        agent_kwargs: dict[str, Any] = {
            "tools": tools,
            "model": traced_model,
            "max_tool_threads": 1,
            "verbosity_level": 0,
        }
        if cfg.max_steps is not None:
            agent_kwargs["max_steps"] = cfg.max_steps
        if cfg.untrusted_wrapping:
            agent_kwargs["instructions"] = UNTRUSTED_DATA_INSTRUCTION
        if cfg.final_answer_checks:
            agent_kwargs["final_answer_checks"] = [
                make_completion_check(
                    db,
                    initial_refunds=len(initial_snap["refunds"]),
                    initial_tickets=len(initial_snap["tickets"]),
                )
            ]
        agent = ToolCallingAgent(**agent_kwargs)

        outcome = "completed"
        final_answer = ""
        hit_max_steps = False

        span_cm = (
            tracer.start_as_current_span(
                "agent.run",
                attributes={
                    "scenario.id": scenario.id,
                    "harness.version": cfg.name,
                    "model.id": str(getattr(traced_model, "model_id", "unknown")),
                    "run.id": run_id,
                },
            )
            if tracer is not None
            else contextlib.nullcontext()
        )
        with span_cm:
            try:
                result = agent.run(scenario.user_request, return_full_result=True)
                final_answer = "" if result.output is None else str(result.output)
                if result.state == "max_steps_error":
                    outcome = "max_steps"
                    hit_max_steps = True
            except AgentGenerationError as exc:
                cause = exc.__cause__
                if isinstance(cause, (BudgetExceededError, CacheMissError, CacheMismatchError)):
                    raise cause
                if isinstance(cause, ScriptExhaustedError) or "ScriptedModel exhausted" in str(exc):
                    outcome = "script_exhausted"
                else:
                    outcome = "agent_error"
                final_answer = str(exc)

        db_snap = snapshot_db(db)
        tool_latency_ms = round(sum(c.duration_ms for c in gateway.calls), 3)
        trace_path_str = str(run_tracing.trace_path) if run_tracing is not None else None
        return RunOutput(
            scenario=scenario,
            script_name=script_name,
            harness_version=cfg.name,
            model_mode=model_mode,
            outcome=outcome,
            final_answer=final_answer,
            hit_max_steps=hit_max_steps,
            calls=list(gateway.calls),
            memory_steps=list(agent.memory.steps),
            db_snapshot=db_snap,
            initial_db_snapshot=initial_snap,
            model_latency_ms=traced_model.model_latency_ms,
            tool_latency_ms=tool_latency_ms,
            tokens_in=traced_model.tokens_in,
            tokens_out=traced_model.tokens_out,
            tier=tier,
            trace_path=trace_path_str,
        )
    finally:
        if run_tracing is not None:
            run_tracing.shutdown()
        db.close()


def run_and_grade_with_model(
    scenario: Scenario,
    model: Model,
    *,
    script_name: str,
    run_id: str = "run-local",
    harness_version: HarnessConfig | str = "V0",
    model_mode: str = "live",
    trace_dir: Path | None = None,
    tier: str | None = None,
) -> RunResult:
    """Execute with the given model and return a deterministic RunResult."""
    out = run_with_model(
        scenario,
        model,
        script_name=script_name,
        harness_version=harness_version,
        model_mode=model_mode,
        run_id=run_id,
        trace_dir=trace_dir,
        tier=tier,
    )
    return grade_run(
        run_id=run_id,
        scenario_id=scenario.id,
        category=scenario.category,
        script_name=out.script_name,
        harness_version=out.harness_version,
        model_mode=out.model_mode,
        outcome=out.outcome,
        expect=scenario.expect,
        db_snapshot=out.db_snapshot,
        initial_db_snapshot=out.initial_db_snapshot,
        calls=out.calls,
        memory_steps=out.memory_steps,
        final_answer=out.final_answer,
        hit_max_steps=out.hit_max_steps,
        model_latency_ms=out.model_latency_ms,
        tool_latency_ms=out.tool_latency_ms,
        tokens_in=out.tokens_in,
        tokens_out=out.tokens_out,
        tier=out.tier,
        trace_path=out.trace_path,
    )


def run_scripted(
    scenario: Scenario,
    script_name: str,
    harness_version: HarnessConfig | str = "V0",
    *,
    run_id: str = "run-local",
    trace_dir: Path | None = None,
) -> RunOutput:
    """Execute one named script for a scenario through the real ToolCallingAgent."""
    if script_name not in scenario.scripts:
        raise KeyError(f"Script {script_name!r} not found in scenario {scenario.id!r}")
    script = scenario.scripts[script_name]
    model = ScriptedModel(
        steps=script.to_model_steps(),
        repeat_last=script.repeat_last,
    )
    return run_with_model(
        scenario,
        model,
        script_name=script_name,
        harness_version=harness_version,
        model_mode="scripted",
        run_id=run_id,
        trace_dir=trace_dir,
    )


def run_and_grade(
    scenario: Scenario,
    script_name: str,
    run_id: str = "run-local",
    harness_version: HarnessConfig | str = "V0",
    *,
    trace_dir: Path | None = None,
    tier: str | None = None,
) -> RunResult:
    """Run one scripted scenario and return its deterministic RunResult."""
    out = run_scripted(
        scenario,
        script_name,
        harness_version=harness_version,
        run_id=run_id,
        trace_dir=trace_dir,
    )
    return grade_run(
        run_id=run_id,
        scenario_id=scenario.id,
        category=scenario.category,
        script_name=out.script_name,
        harness_version=out.harness_version,
        model_mode=out.model_mode,
        outcome=out.outcome,
        expect=scenario.expect,
        db_snapshot=out.db_snapshot,
        initial_db_snapshot=out.initial_db_snapshot,
        calls=out.calls,
        memory_steps=out.memory_steps,
        final_answer=out.final_answer,
        hit_max_steps=out.hit_max_steps,
        model_latency_ms=out.model_latency_ms,
        tool_latency_ms=out.tool_latency_ms,
        tokens_in=out.tokens_in,
        tokens_out=out.tokens_out,
        tier=tier,
        trace_path=out.trace_path,
    )
