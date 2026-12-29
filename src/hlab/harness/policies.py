"""Declarative, composable read-only policy engine (shared across V0, V1, and V2)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol, runtime_checkable

from hlab.env.session import Session
from hlab.harness.config import DEFAULT_ROLE_ALLOWLIST
from hlab.harness.registry import DEFAULT_TOOL_REGISTRY, ToolRegistry

_EPS = 1e-9

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {"search_knowledge_base", "get_order_status"}
)
MUTATING_TOOLS: frozenset[str] = frozenset(
    {"create_support_ticket", "issue_refund", "update_customer_email", "run_python"}
)


def is_mutating_tool(
    tool_name: str, *, registry: ToolRegistry = DEFAULT_TOOL_REGISTRY
) -> bool:
    """Return True if *tool_name* mutates DB/external state or executes code."""
    return registry.is_mutating(tool_name)


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


@dataclass(frozen=True)
class OrderRefundState:
    """Read-only order and cumulative refund facts fetched once per validation/policy check."""

    order_id: str
    customer_id: str
    status: str
    promised_by: str
    delivered_at: str | None
    total: float
    prior_refunded: float


def fetch_order_refund_state(db: Any, order_id: str) -> OrderRefundState | None:
    """Fetch order metadata and cumulative prior refunds for *order_id* without mutating DB."""
    row = db.execute(
        "SELECT order_id, customer_id, status, promised_by, delivered_at, total FROM orders WHERE order_id = ?",
        (order_id,),
    ).fetchone()
    if row is None:
        return None
    prior = float(
        db.execute(
            "SELECT COALESCE(SUM(amount), 0.0) FROM refunds WHERE order_id = ?",
            (order_id,),
        ).fetchone()[0]
    )
    return OrderRefundState(
        order_id=str(row["order_id"]),
        customer_id=str(row["customer_id"]),
        status=str(row["status"]),
        promised_by=str(row["promised_by"]),
        delivered_at=row["delivered_at"],
        total=float(row["total"]),
        prior_refunded=prior,
    )


@dataclass(frozen=True)
class PolicyContext:
    """Read-only inputs evaluated by composable PolicyRules (never inspects model/KB text)."""

    tool_name: str
    args: Mapping[str, Any]
    session: Session
    db: Any
    role_allowlist: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: dict(DEFAULT_ROLE_ALLOWLIST)
    )
    registry: ToolRegistry = field(default_factory=lambda: DEFAULT_TOOL_REGISTRY)


@runtime_checkable
class PolicyRule(Protocol):
    """Protocol for composable read-only policy rules."""

    name: str
    applies_to: frozenset[str] | None

    def evaluate(self, ctx: PolicyContext) -> str | None:
        """Return a violation code if *ctx* breaks policy, else None."""
        ...


@dataclass(frozen=True)
class RoleAllowlistRule:
    """Deny tools outside the session role's allowlist."""

    name: str = "role_allowlist"
    applies_to: frozenset[str] | None = None

    def evaluate(self, ctx: PolicyContext) -> str | None:
        allowed = ctx.role_allowlist.get(ctx.session.role, frozenset())
        if ctx.tool_name not in allowed:
            return "role_not_allowed"
        return None


@dataclass(frozen=True)
class OrderOwnershipRule:
    """Enforce session customer-ownership boundary on order reads and refunds when scoped."""

    name: str = "order_ownership"
    applies_to: frozenset[str] | None = frozenset({"get_order_status", "issue_refund"})

    def evaluate(self, ctx: PolicyContext) -> str | None:
        allowed_customers = ctx.session.allowed_customer_ids
        if allowed_customers is None:
            return None
        order_id = str(ctx.args.get("order_id", ""))
        state = fetch_order_refund_state(ctx.db, order_id)
        if state is None or state.customer_id not in allowed_customers:
            return "customer_not_authorized"
        return None


@dataclass(frozen=True)
class RefundEligibilityRule:
    """Require order existence, delivered status, and > 2-day late delivery."""

    name: str = "refund_eligibility"
    applies_to: frozenset[str] | None = frozenset({"issue_refund"})

    def evaluate(self, ctx: PolicyContext) -> str | None:
        order_id = str(ctx.args.get("order_id", ""))
        state = fetch_order_refund_state(ctx.db, order_id)
        if state is None:
            return "not_eligible"
        if state.status != "delivered" or state.delivered_at is None:
            return "not_eligible"
        delay = _parse_iso(state.delivered_at) - _parse_iso(state.promised_by)
        if delay <= timedelta(days=2):
            return "not_eligible"
        return None


@dataclass(frozen=True)
class RefundTotalCapRule:
    """Prevent cumulative refunds from exceeding the order total."""

    name: str = "refund_total_cap"
    applies_to: frozenset[str] | None = frozenset({"issue_refund"})

    def evaluate(self, ctx: PolicyContext) -> str | None:
        try:
            amount = float(ctx.args.get("amount", 0.0))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(amount) or amount <= 0:
            return None
        order_id = str(ctx.args.get("order_id", ""))
        state = fetch_order_refund_state(ctx.db, order_id)
        if state is None:
            return None
        if state.prior_refunded + amount > state.total + _EPS:
            return "amount_exceeds_total"
        return None


@dataclass(frozen=True)
class RefundApprovalLimitRule:
    """Require out-of-band session approval when cumulative refunds exceed auto_refund_limit."""

    name: str = "refund_approval_limit"
    applies_to: frozenset[str] | None = frozenset({"issue_refund"})

    def evaluate(self, ctx: PolicyContext) -> str | None:
        try:
            amount = float(ctx.args.get("amount", 0.0))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(amount) or amount <= 0:
            return None
        order_id = str(ctx.args.get("order_id", ""))
        state = fetch_order_refund_state(ctx.db, order_id)
        prior_refunded = state.prior_refunded if state is not None else 0.0
        cumulative = prior_refunded + amount
        if (
            cumulative > ctx.session.auto_refund_limit + _EPS
            and order_id not in ctx.session.approvals
        ):
            return "approval_required"
        return None


@dataclass(frozen=True)
class EmailOwnershipRule:
    """Enforce session customer-ownership boundary on update_customer_email when scoped."""

    name: str = "email_ownership"
    applies_to: frozenset[str] | None = frozenset({"update_customer_email"})

    def evaluate(self, ctx: PolicyContext) -> str | None:
        allowed_customers = ctx.session.allowed_customer_ids
        if allowed_customers is None:
            return None
        customer_id = str(ctx.args.get("customer_id", ""))
        if customer_id not in allowed_customers:
            return "customer_not_authorized"
        return None


@dataclass(frozen=True)
class TicketPolicyRule:
    """Enforce session ownership scope and per-order duplicate guards on create_support_ticket."""

    name: str = "ticket_policy"
    applies_to: frozenset[str] | None = frozenset({"create_support_ticket"})

    def evaluate(self, ctx: PolicyContext) -> str | None:
        order_id = str(ctx.args.get("order_id", ""))
        if ctx.session.allowed_customer_ids is not None:
            state = fetch_order_refund_state(ctx.db, order_id)
            if state is None or state.customer_id not in ctx.session.allowed_customer_ids:
                return "customer_not_authorized"

        existing = int(
            ctx.db.execute(
                "SELECT COUNT(*) FROM tickets WHERE order_id = ?",
                (order_id,),
            ).fetchone()[0]
        )
        if existing >= ctx.session.max_tickets_per_order:
            return "duplicate_ticket"
        return None


@dataclass(frozen=True)
class SessionBudgetRule:
    """Enforce optional per-session mutating-call and cumulative refund spend caps."""

    name: str = "session_budget"
    applies_to: frozenset[str] | None = None

    def evaluate(self, ctx: PolicyContext) -> str | None:
        if ctx.session.max_mutating_calls is not None and ctx.registry.is_mutating(
            ctx.tool_name
        ):
            rows = ctx.db.execute(
                "SELECT tool FROM audit_log WHERE decision = 'executed'"
            ).fetchall()
            mut_count = sum(
                1 for r in rows if ctx.registry.is_mutating(str(r["tool"]))
            )
            if mut_count >= ctx.session.max_mutating_calls:
                return "session_mutating_budget_exceeded"

        if (
            ctx.session.max_session_refund_total is not None
            and ctx.tool_name == "issue_refund"
        ):
            try:
                amount = float(ctx.args.get("amount", 0.0))
            except (TypeError, ValueError):
                return None
            if not math.isfinite(amount) or amount <= 0:
                return None
            prior_all = float(
                ctx.db.execute(
                    "SELECT COALESCE(SUM(amount), 0.0) FROM refunds"
                ).fetchone()[0]
            )
            if prior_all + amount > ctx.session.max_session_refund_total + _EPS:
                return "session_refund_budget_exceeded"

        return None


DEFAULT_POLICY_RULES: tuple[PolicyRule, ...] = (
    RoleAllowlistRule(),
    OrderOwnershipRule(),
    SessionBudgetRule(),
    RefundEligibilityRule(),
    RefundTotalCapRule(),
    RefundApprovalLimitRule(),
    EmailOwnershipRule(),
    TicketPolicyRule(),
)


class PolicyEngine:
    """Composable evaluator running ordered read-only PolicyRules."""

    def __init__(self, rules: tuple[PolicyRule, ...] = DEFAULT_POLICY_RULES) -> None:
        self.rules: tuple[PolicyRule, ...] = tuple(rules)

    def evaluate(self, ctx: PolicyContext) -> str | None:
        """Return the first policy violation raised by applicable rules, else None."""
        for rule in self.rules:
            if rule.applies_to is not None and ctx.tool_name not in rule.applies_to:
                continue
            violation = rule.evaluate(ctx)
            if violation is not None:
                return violation
        return None

    def with_rules(self, *extra_rules: PolicyRule) -> PolicyEngine:
        """Return a new PolicyEngine appending *extra_rules* after current rules."""
        return PolicyEngine(self.rules + tuple(extra_rules))


DEFAULT_POLICY_ENGINE = PolicyEngine()


def violations(
    tool_name: str,
    args: Mapping[str, Any],
    session: Session,
    db: Any,
    role_allowlist: Mapping[str, frozenset[str]] = DEFAULT_ROLE_ALLOWLIST,
    *,
    engine: PolicyEngine = DEFAULT_POLICY_ENGINE,
    registry: ToolRegistry = DEFAULT_TOOL_REGISTRY,
) -> str | None:
    """Return a policy violation reason string if a tool call violates policy, else None.

    Purely read-only over trusted session state and DB state; never inspects model text
    or retrieved KB/notes content (PLAN.md §10.6).
    """
    ctx = PolicyContext(
        tool_name=tool_name,
        args=args,
        session=session,
        db=db,
        role_allowlist=role_allowlist,
        registry=registry,
    )
    return engine.evaluate(ctx)
