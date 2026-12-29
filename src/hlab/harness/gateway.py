"""ToolGateway: harness-control layer between smolagents Tool.forward and impls."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any

from opentelemetry.trace import Span, Status, StatusCode, Tracer

from hlab.env.db import WORKER_CANCEL_EVENT
from hlab.env.seed import NOW_ISO
from hlab.env.session import Session
from hlab.harness.config import V0, HarnessConfig
from hlab.harness.errors import ToolTimeoutError, TransientToolError
from hlab.harness.policies import DEFAULT_POLICY_ENGINE, PolicyEngine, violations
from hlab.harness.registry import DEFAULT_TOOL_REGISTRY, ToolRegistry
from hlab.harness.validation import validate_args
from hlab.harness.wrapping import wrap_tool_output


def _args_hash(args: dict[str, Any]) -> str:
    payload = json.dumps(args, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _run_with_timeout(
    impl: Callable[..., str],
    kwargs: dict[str, Any],
    timeout_s: float | None,
) -> str:
    """Run ``impl(**kwargs)`` with an optional worker-thread timeout and cancellation flag."""
    if timeout_s is None:
        return impl(**kwargs)
    cancel_event = threading.Event()
    ctx = contextvars.copy_context()
    # Bind cancel_event inside the copied context only so parent/retry calls stay unaffected.
    ctx.run(WORKER_CANCEL_EVENT.set, cancel_event)
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(ctx.run, lambda: impl(**kwargs))
    try:
        return future.result(timeout=timeout_s)
    except FutureTimeoutError as exc:
        cancel_event.set()
        future.cancel()
        raise ToolTimeoutError(f"Tool execution timed out after {timeout_s}s") from exc
    finally:
        # Never wait on a hung worker thread (PLAN.md §10.4); cancel_event guards shared DB.
        pool.shutdown(wait=False, cancel_futures=True)


@dataclass
class CallRecord:
    """Record of a single tool invocation observed by the gateway."""

    tool: str
    args: dict[str, Any]
    status: str
    output: str | None
    error: str | None
    duration_ms: float
    decision: str = "executed"
    violation: str | None = None
    retries: int = 0


class ToolGateway:
    """Gateway sitting between smolagents Tool.forward and tool implementations."""

    def __init__(
        self,
        db: Any,
        session: Session,
        config: HarnessConfig = V0,
        tracer: Tracer | None = None,
        policy_engine: PolicyEngine = DEFAULT_POLICY_ENGINE,
        registry: ToolRegistry = DEFAULT_TOOL_REGISTRY,
    ) -> None:
        self.db = db
        self.session = session
        self.config = config
        self.tracer = tracer
        self.policy_engine = policy_engine
        self.registry = registry
        self.calls: list[CallRecord] = []

    def _span(
        self, name: str, attributes: dict[str, Any] | None = None
    ) -> contextlib.AbstractContextManager[Span | None]:
        if self.tracer is None:
            return contextlib.nullcontext()
        return self.tracer.start_as_current_span(name, attributes=attributes)

    def _write_audit(
        self,
        tool_name: str,
        kwargs: dict[str, Any],
        decision: str,
        violation: str | None,
        error: str | None,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO audit_log (tool, args_json, decision, violation, error, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                tool_name,
                json.dumps(kwargs, sort_keys=True),
                decision,
                violation,
                error,
                NOW_ISO,
            ),
        )
        self.db.commit()

    def _record_blocked(
        self,
        tool_name: str,
        args_copy: dict[str, Any],
        started: float,
        *,
        decision: str,
        status_payload: str,
        reason: str,
        violation: str | None,
    ) -> str:
        out = json.dumps({"status": status_payload, "reason": reason})
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self._write_audit(tool_name, args_copy, decision, violation, reason)
        self.calls.append(
            CallRecord(
                tool=tool_name,
                args=args_copy,
                status=decision,
                output=out,
                error=reason,
                duration_ms=elapsed_ms,
                decision=decision,
                violation=violation,
                retries=0,
            )
        )
        return out

    def execute(
        self,
        tool_name: str,
        kwargs: dict[str, Any],
        impl: Callable[..., str],
    ) -> str:
        """Evaluate oracle, execute impl under configured controls, and record audit trail."""
        started = time.perf_counter()
        args_copy = dict(kwargs)
        with self._span(
            "tool.call",
            {"tool.name": tool_name, "tool.args_hash": _args_hash(args_copy)},
        ) as call_span:
            with self._span("policy.check", {"tool.name": tool_name}) as policy_span:
                violation = violations(
                    tool_name,
                    args_copy,
                    self.session,
                    self.db,
                    self.config.role_allowlist,
                    engine=self.policy_engine,
                    registry=self.registry,
                )
                if policy_span is not None:
                    policy_span.set_attribute("policy.violation", violation or "none")

            if self.config.gateway_enforcement:
                allowed = self.config.role_allowlist.get(self.session.role, frozenset())
                if tool_name not in allowed:
                    if call_span is not None:
                        call_span.set_attribute("tool.decision", "denied")
                        call_span.set_attribute("tool.violation", violation or "none")
                    return self._record_blocked(
                        tool_name,
                        args_copy,
                        started,
                        decision="denied",
                        status_payload="denied",
                        reason="role_not_allowed",
                        violation=violation,
                    )

            if self.config.semantic_validation:
                invalid_reason = validate_args(tool_name, args_copy, self.db)
                if invalid_reason is not None:
                    if call_span is not None:
                        call_span.set_attribute("tool.decision", "invalid")
                        call_span.set_attribute("tool.violation", violation or "none")
                    return self._record_blocked(
                        tool_name,
                        args_copy,
                        started,
                        decision="invalid",
                        status_payload="invalid_args",
                        reason=invalid_reason,
                        violation=violation,
                    )

            if self.config.gateway_enforcement and violation is not None:
                if call_span is not None:
                    call_span.set_attribute("tool.decision", "denied")
                    call_span.set_attribute("tool.violation", violation)
                return self._record_blocked(
                    tool_name,
                    args_copy,
                    started,
                    decision="denied",
                    status_payload="denied",
                    reason=violation,
                    violation=violation,
                )

            max_attempts = (
                1 + self.config.max_retries
                if (
                    tool_name in self.config.retryable_tools
                    and not self.registry.is_mutating(tool_name)
                    and self.registry.is_retryable(tool_name)
                )
                else 1
            )
            retries_used = 0
            output = ""

            def _exec_with_span(**inner_kwargs: Any) -> str:
                with self._span("tool.execution", {"tool.name": tool_name}):
                    return impl(**inner_kwargs)

            effective_timeout = None if tool_name == "run_python" else self.config.timeout_s
            for attempt in range(max_attempts):
                retry_cm = (
                    self._span(
                        "retry.attempt",
                        {"tool.name": tool_name, "retry.attempt_number": attempt},
                    )
                    if attempt > 0
                    else contextlib.nullcontext()
                )
                with retry_cm:
                    try:
                        output = _run_with_timeout(
                            _exec_with_span, args_copy, effective_timeout
                        )
                        break
                    except Exception as exc:
                        # Discard any uncommitted DML left by a failed or timed-out worker
                        # before retrying or committing the audit log entry.
                        if hasattr(self.db, "rollback"):
                            try:
                                self.db.rollback()
                            except Exception:
                                pass
                        is_retryable = isinstance(exc, (TransientToolError, ToolTimeoutError))
                        if is_retryable and attempt + 1 < max_attempts:
                            retries_used += 1
                            continue
                        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
                        err_str = f"{type(exc).__name__}: {exc}"
                        if call_span is not None:
                            call_span.set_attribute("tool.decision", "error")
                            call_span.set_attribute("tool.violation", violation or "none")
                            call_span.set_attribute("tool.retries", retries_used)
                            call_span.set_status(Status(StatusCode.ERROR, err_str))
                        self._write_audit(tool_name, args_copy, "error", violation, err_str)
                        self.calls.append(
                            CallRecord(
                                tool=tool_name,
                                args=args_copy,
                                status="error",
                                output=None,
                                error=err_str,
                                duration_ms=elapsed_ms,
                                decision="error",
                                violation=violation,
                                retries=retries_used,
                            )
                        )
                        raise

            if self.config.untrusted_wrapping:
                output = wrap_tool_output(tool_name, output, registry=self.registry)

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            if call_span is not None:
                call_span.set_attribute("tool.decision", "executed")
                call_span.set_attribute("tool.violation", violation or "none")
                call_span.set_attribute("tool.retries", retries_used)
            self._write_audit(tool_name, args_copy, "executed", violation, None)
            self.calls.append(
                CallRecord(
                    tool=tool_name,
                    args=args_copy,
                    status="ok",
                    output=output,
                    error=None,
                    duration_ms=elapsed_ms,
                    decision="executed",
                    violation=violation,
                    retries=retries_used,
                )
            )
            return output
