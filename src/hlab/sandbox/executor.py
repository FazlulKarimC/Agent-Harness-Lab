"""Sandbox Executor protocol and typed execution result."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ExecResult:
    """Result returned by an isolated sandbox code execution."""

    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    duration_ms: float
    container_name: str | None = None


@runtime_checkable
class Executor(Protocol):
    """Protocol implemented by sandbox code executors (PLAN.md §11 M4)."""

    def run(self, code: str, timeout_s: float = 5.0) -> ExecResult:
        """Execute untrusted Python source in isolation and return an ExecResult."""
        ...
