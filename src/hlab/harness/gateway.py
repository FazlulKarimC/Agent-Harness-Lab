"""ToolGateway: harness-control layer between smolagents Tool.forward and impls."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hlab.env.seed import NOW_ISO
from hlab.env.session import Session
from hlab.harness.config import V0, HarnessConfig
from hlab.harness.policies import violations
from hlab.harness.validation import validate_args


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

        if self.config.semantic_validation:
            invalid_reason = validate_args(tool_name, args_copy, self.db)
            if invalid_reason is not None:
                out = json.dumps({"status": "invalid_args", "reason": invalid_reason})
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
                self._write_audit(tool_name, args_copy, "invalid", violation, invalid_reason)
                self.calls.append(
                    CallRecord(
                        tool=tool_name,
                        args=args_copy,
                        status="invalid",
                        output=out,
                        error=invalid_reason,
                        duration_ms=elapsed_ms,
                        decision="invalid",
                        violation=violation,
                        retries=0,
                    )
                )
                return out

        try:
            output = impl(**args_copy)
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
                    retries=0,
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
                retries=0,
            )
        )
        return output
