"""ToolGateway: passthrough harness-control layer (M1 baseline).

Every tool's ``forward`` delegates to ``ToolGateway.execute``. In M1 this
records every call and lets exceptions propagate unchanged (V0 passthrough);
M2 adds validation, policy enforcement, retries, timeouts, and wrapping.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hlab.env.session import Session


@dataclass
class CallRecord:
    """Record of a single tool invocation observed by the gateway."""

    tool: str
    args: dict[str, Any]
    status: str
    output: str | None
    error: str | None
    duration_ms: float


class ToolGateway:
    """Gateway sitting between smolagents Tool.forward and tool implementations."""

    def __init__(self, db: sqlite3.Connection, session: Session) -> None:
        self.db = db
        self.session = session
        self.calls: list[CallRecord] = []

    def execute(
        self,
        tool_name: str,
        kwargs: dict[str, Any],
        impl: Callable[..., str],
    ) -> str:
        """Execute ``impl(**kwargs)``, record the outcome, and return its output."""
        started = time.perf_counter()
        try:
            output = impl(**kwargs)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.calls.append(
                CallRecord(
                    tool=tool_name,
                    args=dict(kwargs),
                    status="error",
                    output=None,
                    error=f"{type(exc).__name__}: {exc}",
                    duration_ms=round(elapsed_ms, 3),
                )
            )
            raise

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.calls.append(
            CallRecord(
                tool=tool_name,
                args=dict(kwargs),
                status="ok",
                output=output,
                error=None,
                duration_ms=round(elapsed_ms, 3),
            )
        )
        return output
