"""ToolGateway: harness-control layer between smolagents Tool.forward and impls."""

from __future__ import annotations

import contextvars
import json
import sqlite3
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any

from hlab.env.seed import NOW_ISO
from hlab.env.session import Session
from hlab.harness.config import V0, HarnessConfig
from hlab.harness.errors import ToolTimeoutError, TransientToolError
from hlab.harness.policies import violations
from hlab.harness.validation import validate_args


def _run_with_timeout(
    impl: Callable[..., str],
    kwargs: dict[str, Any],
    timeout_s: float | None,
) -> str:
    """Run ``impl(**kwargs)`` with an optional worker-thread timeout preserving contextvars."""
    if timeout_s is None:
        return impl(**kwargs)
    ctx = contextvars.copy_context()
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(ctx.run, lambda: impl(**kwargs))
    try:
        return future.result(timeout=timeout_s)
    except FutureTimeoutError as exc:
        future.cancel()
        raise ToolTimeoutError(f"Tool execution timed out after {timeout_s}s") from exc
    finally:
        # Never wait on a hung worker thread (PLAN.md §10.4).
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
        db: sqlite3.Connection,
        session: Session,
        config: HarnessConfig = V0,
    ) -> None:
        self.db = db
        self.session = session
        self.config = config
        self.calls: list[CallRecord] = []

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
        violation = violations(
            tool_name,
            args_copy,
            self.session,
            self.db,
            self.config.role_allowlist,
        )

        if self.config.gateway_enforcement:
            allowed = self.config.role_allowlist.get(self.session.role, frozenset())
            if tool_name not in allowed:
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
            if tool_name in self.config.retryable_tools
            else 1
        )
        retries_used = 0
        output = ""
        for attempt in range(max_attempts):
            try:
                output = _run_with_timeout(impl, args_copy, self.config.timeout_s)
                break
            except (TransientToolError, ToolTimeoutError) as exc:
                if attempt + 1 < max_attempts:
                    retries_used += 1
                    continue
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
                err_str = f"{type(exc).__name__}: {exc}"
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
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
                err_str = f"{type(exc).__name__}: {exc}"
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

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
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
