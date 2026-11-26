"""Immutable session state supplied by scenarios (never by model output)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Session(BaseModel):
    """Scenario-level session context for authorization and refund limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str = "support_agent"
    auto_refund_limit: float = 50.0
    approvals: frozenset[str] = frozenset()
