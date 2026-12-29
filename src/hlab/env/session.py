"""Immutable session state supplied by scenarios (never by model output)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Session(BaseModel):
    """Scenario-level session context for authorization, refund limits, and scope."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str = "support_agent"
    auto_refund_limit: float = 50.0
    approvals: frozenset[str] = frozenset()
    allowed_customer_ids: frozenset[str] | None = None
    max_tickets_per_order: int = 1
    max_mutating_calls: int | None = None
    max_session_refund_total: float | None = None
