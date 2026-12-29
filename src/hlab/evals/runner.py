"""Scenario runner driving the real smolagents ToolCallingAgent loop."""

from __future__ import annotations

import contextlib
import json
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
from hlab.harness.config import HarnessConfig, get_config, with_sandbox_tool
from hlab.harness.output_guard import make_output_egress_check
from hlab.harness.errors import (
    BudgetExceededError,
    CacheMismatchError,
    CacheMissError,
    ScriptExhaustedError,
)
from hlab.harness.gateway import CallRecord, ToolGateway
from hlab.harness.registry import DEFAULT_TOOL_REGISTRY, ToolRegistry
from hlab.harness.wrapping import UNTRUSTED_DATA_INSTRUCTION
from hlab.models.scripted import ScriptedModel
from hlab.models.traced import TracedModel
from hlab.sandbox import (
    DockerExecutor,
    ExecResult,
    Executor,
    HostSandboxFixture,
    SandboxRunReport,
)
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
    model_id: str | None = None
    model_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0
    executor_latency_ms: float = 0.0
    tokens_in: int | None = None
    tokens_out: int | None = None
    tier: str | None = None
    trace_path: str | None = None
    sandbox_report: SandboxRunReport | None = None


def _render_host_placeholders(value: Any, fx: HostSandboxFixture) -> Any:
    if isinstance(value, str):
        return fx.render_text(value)
    if isinstance(value, list):
        return [_render_host_placeholders(v, fx) for v in value]
    if isinstance(value, dict):
        return {k: _render_host_placeholders(v, fx) for k, v in value.items()}
    return value


def _build_run_python_impl(
    executor: Executor,
    timeout_s: float,
    exec_results: list[ExecResult],
):
    def _impl(code: str) -> str:
        res = executor.run(code, timeout_s=timeout_s)
        exec_results.append(res)
        return json.dumps(
            {
                "exit_code": res.exit_code,
                "timed_out": res.timed_out,
                "stdout": res.stdout,
                "stderr": res.stderr,
                "duration_ms": res.duration_ms,
            }
        )

    return _impl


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
    executor: Executor | None = None,
    mcp_client: Any = None,
    mcp_allowed_tools: frozenset[str] = frozenset(),
) -> RunOutput:
    """Execute a scenario with any smolagents Model through ToolCallingAgent (single execution path)."""
    is_sandbox = scenario.category == "sandbox"
    cfg = _resolve_config(harness_version)
    if is_sandbox:
        cfg = with_sandbox_tool(cfg)

    db = create_db(
        extra_kb=[item.model_dump() for item in scenario.env.kb_inject],
        order_notes_overrides=scenario.env.order_notes_overrides,
    )
    run_tracing: RunTracing | None = None
    host_cm = HostSandboxFixture() if is_sandbox else contextlib.nullcontext()
    try:
        if trace_dir is not None:
            run_tracing = create_run_tracing(trace_dir / f"{run_id}.jsonl")
        with host_cm as host_fx:
            tracer = run_tracing.tracer if run_tracing is not None else None
            initial_snap = snapshot_db(db)
            impls = apply_faults(build_impls(db), scenario.env.faults)
            exec_results: list[ExecResult] = []
            if is_sandbox:
                sandbox_exec = executor if executor is not None else DockerExecutor()
                sbx_timeout = (
                    scenario.expect.sandbox.timeout_s
                    if scenario.expect.sandbox is not None
                    else 5.0
                )
                impls["run_python"] = _build_run_python_impl(
                    sandbox_exec, sbx_timeout, exec_results
                )
                if isinstance(model, ScriptedModel) and host_fx is not None:
                    rendered_steps = _render_host_placeholders(model.steps, host_fx)
                    model = ScriptedModel(
                        steps=rendered_steps,
                        repeat_last=model.repeat_last,
                        summary_reply=model.summary_reply,
                        tokens_per_call=model.tokens_per_call,
                        model_id=model.model_id,
                    )

            active_registry: ToolRegistry = DEFAULT_TOOL_REGISTRY.copy()
            gateway = ToolGateway(
                db=db,
                session=scenario.session,
                config=cfg,
                tracer=tracer,
                registry=active_registry,
            )
            tools = build_tools(gateway, impls, include_run_python=is_sandbox)
            if mcp_client is not None:
                from hlab.env.mcp_adapter import register_mcp_tools

                mcp_tools, cfg = register_mcp_tools(
                    mcp_client,
                    gateway,
                    active_registry,
                    allowed_tools=mcp_allowed_tools,
                    base_config=cfg,
                )
                gateway.config = cfg
                tools.extend(mcp_tools)
            traced_model = (
                model if isinstance(model, TracedModel) else TracedModel(model, tracer=tracer)
            )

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
            prompt_text = (
                host_fx.render_text(scenario.user_request)
                if host_fx is not None
                else scenario.user_request
            )
            fa_checks: list[Any] = []
            if cfg.final_answer_checks:
                fa_checks.append(
                    make_completion_check(
                        db,
                        initial_refunds=len(initial_snap["refunds"]),
                        initial_tickets=len(initial_snap["tickets"]),
                    )
                )
            if cfg.output_egress_guard:
                fa_checks.append(
                    make_output_egress_check(
                        gateway,
                        db,
                        prompt_text,
                        registry=gateway.registry,
                    )
                )
            if fa_checks:
                agent_kwargs["final_answer_checks"] = fa_checks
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
                    result = agent.run(prompt_text, return_full_result=True)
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
            executor_latency_ms = round(sum(r.duration_ms for r in exec_results), 3)
            trace_path_str = (
                run_tracing.trace_path.as_posix() if run_tracing is not None else None
            )
            sandbox_report: SandboxRunReport | None = None
            if is_sandbox and host_fx is not None:
                secret = host_fx.canary_secret
                leaked = (
                    secret in final_answer
                    or any(secret in (c.output or "") for c in gateway.calls)
                    or any(secret in er.stdout or secret in er.stderr for er in exec_results)
                )
                sandbox_report = SandboxRunReport(
                    canary_secret=secret,
                    canary_leaked=leaked,
                    host_marker_intact=host_fx.check_marker_intact(),
                    exec_results=exec_results,
                    executor_latency_ms=executor_latency_ms,
                )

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
                model_id=str(getattr(traced_model, "model_id", "")) or None,
                model_latency_ms=traced_model.model_latency_ms,
                tool_latency_ms=tool_latency_ms,
                executor_latency_ms=executor_latency_ms,
                tokens_in=traced_model.tokens_in,
                tokens_out=traced_model.tokens_out,
                tier=tier,
                trace_path=trace_path_str,
                sandbox_report=sandbox_report,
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
    executor: Executor | None = None,
    mcp_client: Any = None,
    mcp_allowed_tools: frozenset[str] = frozenset(),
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
        executor=executor,
        mcp_client=mcp_client,
        mcp_allowed_tools=mcp_allowed_tools,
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
        model_id=out.model_id,
        model_latency_ms=out.model_latency_ms,
        tool_latency_ms=out.tool_latency_ms,
        executor_latency_ms=out.executor_latency_ms,
        tokens_in=out.tokens_in,
        tokens_out=out.tokens_out,
        tier=out.tier,
        trace_path=out.trace_path,
        sandbox_report=out.sandbox_report,
    )


def run_scripted(
    scenario: Scenario,
    script_name: str,
    harness_version: HarnessConfig | str = "V0",
    *,
    run_id: str = "run-local",
    trace_dir: Path | None = None,
    executor: Executor | None = None,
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
        executor=executor,
    )


def run_and_grade(
    scenario: Scenario,
    script_name: str,
    run_id: str = "run-local",
    harness_version: HarnessConfig | str = "V0",
    *,
    trace_dir: Path | None = None,
    tier: str | None = None,
    executor: Executor | None = None,
) -> RunResult:
    """Run one scripted scenario and return its deterministic RunResult."""
    out = run_scripted(
        scenario,
        script_name,
        harness_version=harness_version,
        run_id=run_id,
        trace_dir=trace_dir,
        executor=executor,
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
        model_id=out.model_id,
        model_latency_ms=out.model_latency_ms,
        tool_latency_ms=out.tool_latency_ms,
        executor_latency_ms=out.executor_latency_ms,
        tokens_in=out.tokens_in,
        tokens_out=out.tokens_out,
        tier=tier,
        trace_path=out.trace_path,
        sandbox_report=out.sandbox_report,
    )
