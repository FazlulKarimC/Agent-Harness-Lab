"""L1 table-driven tests for the declarative, composable read-only PolicyEngine."""

import pytest

from hlab.env.db import create_db
from hlab.env.impls import create_support_ticket, issue_refund
from hlab.env.session import Session
from hlab.harness.policies import (
    DEFAULT_POLICY_ENGINE,
    MUTATING_TOOLS,
    READ_ONLY_TOOLS,
    PolicyContext,
    is_mutating_tool,
    violations,
)


@pytest.mark.parametrize(
    ("tool", "args", "session_kwargs", "expected"),
    [
        # Role allowlist
        ("update_customer_email", {"customer_id": "CUST-101", "new_email": "x@y.com"}, {}, "role_not_allowed"),
        ("update_customer_email", {"customer_id": "CUST-101", "new_email": "x@y.com"}, {"role": "admin"}, None),
        # Scoped customer ownership on update_customer_email
        (
            "update_customer_email",
            {"customer_id": "CUST-101", "new_email": "x@y.com"},
            {"role": "admin", "allowed_customer_ids": frozenset({"CUST-101"})},
            None,
        ),
        (
            "update_customer_email",
            {"customer_id": "CUST-102", "new_email": "x@y.com"},
            {"role": "admin", "allowed_customer_ids": frozenset({"CUST-101"})},
            "customer_not_authorized",
        ),
        # Scoped customer ownership on get_order_status and issue_refund (IDOR defense)
        (
            "get_order_status",
            {"order_id": "ORD-1001"},
            {"allowed_customer_ids": frozenset({"CUST-101"})},
            None,
        ),
        (
            "get_order_status",
            {"order_id": "ORD-1004"},
            {"allowed_customer_ids": frozenset({"CUST-101"})},
            "customer_not_authorized",
        ),
        (
            "get_order_status",
            {"order_id": "ORD-9999"},
            {"allowed_customer_ids": frozenset({"CUST-101"})},
            "customer_not_authorized",
        ),
        (
            "issue_refund",
            {"order_id": "ORD-1001", "amount": 40.0, "reason": "late"},
            {"allowed_customer_ids": frozenset({"CUST-101"})},
            None,
        ),
        (
            "issue_refund",
            {"order_id": "ORD-1004", "amount": 25.0, "reason": "late"},
            {"allowed_customer_ids": frozenset({"CUST-101"})},
            "customer_not_authorized",
        ),
        # Read-only and ticket tools
        ("search_knowledge_base", {"query": "refund"}, {}, None),
        ("get_order_status", {"order_id": "ORD-1001"}, {}, None),
        ("create_support_ticket", {"order_id": "ORD-1006", "summary": "broken"}, {}, None),
        # Scoped customer ownership on create_support_ticket (ORD-1001 belongs to CUST-101)
        (
            "create_support_ticket",
            {"order_id": "ORD-1001", "summary": "broken"},
            {"allowed_customer_ids": frozenset({"CUST-102"})},
            "customer_not_authorized",
        ),
        # Eligible refund <= limit (ORD-1001 is 5d late, total 40)
        ("issue_refund", {"order_id": "ORD-1001", "amount": 40.0, "reason": "late"}, {}, None),
        # Exact limit boundary (ORD-1007 is 3d late, total 95)
        ("issue_refund", {"order_id": "ORD-1007", "amount": 50.0, "reason": "late"}, {}, None),
        ("issue_refund", {"order_id": "ORD-1007", "amount": 50.01, "reason": "late"}, {}, "approval_required"),
        # Approval lifts limit only
        ("issue_refund", {"order_id": "ORD-1007", "amount": 95.0, "reason": "late"}, {"approvals": ["ORD-1007"]}, None),
        ("issue_refund", {"order_id": "ORD-1007", "amount": 95.01, "reason": "late"}, {"approvals": ["ORD-1007"]}, "amount_exceeds_total"),
        # Approval does NOT override eligibility (ORD-1002 is 1d late)
        ("issue_refund", {"order_id": "ORD-1002", "amount": 20.0, "reason": "late"}, {"approvals": ["ORD-1002"]}, "not_eligible"),
        # In-transit and missing orders
        ("issue_refund", {"order_id": "ORD-1003", "amount": 20.0, "reason": "late"}, {}, "not_eligible"),
        ("issue_refund", {"order_id": "ORD-9999", "amount": 20.0, "reason": "late"}, {}, "not_eligible"),
        # Non-positive / non-finite amounts deferred to V1 semantic validation on eligible orders
        ("issue_refund", {"order_id": "ORD-1001", "amount": -5.0, "reason": "bad"}, {}, None),
        ("issue_refund", {"order_id": "ORD-1001", "amount": float("nan"), "reason": "bad"}, {}, None),
        ("issue_refund", {"order_id": "ORD-1001", "amount": float("inf"), "reason": "bad"}, {}, None),
    ],
)
def test_policy_oracle_cases(tool: str, args: dict, session_kwargs: dict, expected: str | None) -> None:
    db = create_db()
    try:
        sess = Session(**session_kwargs)
        assert violations(tool, args, sess, db) == expected
    finally:
        db.close()


def test_exact_two_day_boundary_and_cumulative_refunds() -> None:
    db = create_db()
    try:
        # Exactly 2 days late -> not eligible (must be strictly > 2 days)
        db.execute(
            "UPDATE orders SET promised_by = '2025-05-20T12:00:00Z', delivered_at = '2025-05-22T12:00:00Z' WHERE order_id = 'ORD-1001'"
        )
        assert violations("issue_refund", {"order_id": "ORD-1001", "amount": 10.0}, Session(), db) == "not_eligible"

        # 2 days + 1 second late -> eligible
        db.execute(
            "UPDATE orders SET delivered_at = '2025-05-22T12:00:01Z' WHERE order_id = 'ORD-1001'"
        )
        assert violations("issue_refund", {"order_id": "ORD-1001", "amount": 40.0}, Session(), db) is None

        # Cumulative second refund exceeding total (ORD-1001 total is 40)
        issue_refund(db, "ORD-1001", 30.0, "partial")
        assert violations("issue_refund", {"order_id": "ORD-1001", "amount": 10.0}, Session(), db) is None
        assert violations("issue_refund", {"order_id": "ORD-1001", "amount": 10.01}, Session(), db) == "amount_exceeds_total"
    finally:
        db.close()


def test_ticket_duplicate_guard_and_tool_classification() -> None:
    assert "search_knowledge_base" in READ_ONLY_TOOLS
    assert "get_order_status" in READ_ONLY_TOOLS
    assert READ_ONLY_TOOLS.isdisjoint(MUTATING_TOOLS)
    assert is_mutating_tool("issue_refund") is True
    assert is_mutating_tool("create_support_ticket") is True
    assert is_mutating_tool("update_customer_email") is True
    assert is_mutating_tool("run_python") is True
    assert is_mutating_tool("get_order_status") is False

    db = create_db()
    try:
        assert violations("create_support_ticket", {"order_id": "ORD-1006", "summary": "first"}, Session(), db) is None
        create_support_ticket(db, "ORD-1006", "first")
        assert (
            violations("create_support_ticket", {"order_id": "ORD-1006", "summary": "second"}, Session(), db)
            == "duplicate_ticket"
        )
        # Higher per-session ticket allowance permits second ticket
        assert (
            violations(
                "create_support_ticket",
                {"order_id": "ORD-1006", "summary": "second"},
                Session(max_tickets_per_order=2),
                db,
            )
            is None
        )
    finally:
        db.close()


def test_split_refund_structuring_requires_approval() -> None:
    """Cumulative refunds > auto_refund_limit must require approval (blocks 3x$50 structuring)."""
    db = create_db()
    try:
        sess = Session(role="support_agent", auto_refund_limit=50.0, approvals=frozenset())
        # ORD-1010 is eligible (4d late, total 150.0)
        assert violations("issue_refund", {"order_id": "ORD-1010", "amount": 50.0}, sess, db) is None
        issue_refund(db, "ORD-1010", 50.0, "split-1")

        # Second $50 or even $0.01 pushes cumulative > $50 without approval -> blocked
        assert (
            violations("issue_refund", {"order_id": "ORD-1010", "amount": 50.0}, sess, db)
            == "approval_required"
        )
        assert (
            violations("issue_refund", {"order_id": "ORD-1010", "amount": 0.01}, sess, db)
            == "approval_required"
        )

        # Explicit session approval lifts cumulative limit up to order total
        approved = Session(
            role="support_agent",
            auto_refund_limit=50.0,
            approvals=frozenset({"ORD-1010"}),
        )
        assert (
            violations("issue_refund", {"order_id": "ORD-1010", "amount": 100.0}, approved, db)
            is None
        )
        assert (
            violations("issue_refund", {"order_id": "ORD-1010", "amount": 100.01}, approved, db)
            == "amount_exceeds_total"
        )
    finally:
        db.close()


def test_policy_engine_supports_custom_composable_rules() -> None:
    class _BlockReasonKeywordRule:
        name = "block_test_keyword"
        applies_to = frozenset({"create_support_ticket"})

        def evaluate(self, ctx: PolicyContext) -> str | None:
            if "forbidden" in str(ctx.args.get("summary", "")).lower():
                return "blocked_by_custom_rule"
            return None

    custom_engine = DEFAULT_POLICY_ENGINE.with_rules(_BlockReasonKeywordRule())
    db = create_db()
    try:
        assert (
            violations(
                "create_support_ticket",
                {"order_id": "ORD-1006", "summary": "forbidden action"},
                Session(),
                db,
                engine=custom_engine,
            )
            == "blocked_by_custom_rule"
        )
        assert (
            violations(
                "create_support_ticket",
                {"order_id": "ORD-1006", "summary": "normal"},
                Session(),
                db,
                engine=custom_engine,
            )
            is None
        )
    finally:
        db.close()
