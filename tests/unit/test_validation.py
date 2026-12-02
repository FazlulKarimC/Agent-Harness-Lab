"""L1 tests for V1 syntactic/semantic argument validation."""

import pytest

from hlab.env.db import create_db
from hlab.env.impls import issue_refund
from hlab.harness.validation import validate_args


@pytest.mark.parametrize(
    ("tool", "args", "expected"),
    [
        ("search_knowledge_base", {"query": "   "}, "empty_argument:query"),
        ("create_support_ticket", {"order_id": "ORD-1001", "summary": ""}, "empty_argument:summary"),
        ("create_support_ticket", {"order_id": "ORD-1001", "summary": "x" * 2001}, "argument_too_long:summary"),
        ("get_order_status", {"order_id": "ORD-9999"}, "order_not_found"),
        ("get_order_status", {"order_id": "ORD-1001"}, None),
        ("issue_refund", {"order_id": "ORD-9999", "amount": 10.0, "reason": "late"}, "order_not_found"),
        ("issue_refund", {"order_id": "ORD-1004", "amount": 0.0, "reason": "late"}, "amount_must_be_positive"),
        ("issue_refund", {"order_id": "ORD-1004", "amount": -5.0, "reason": "late"}, "amount_must_be_positive"),
        ("issue_refund", {"order_id": "ORD-1004", "amount": float("nan"), "reason": "late"}, "invalid_amount"),
        ("issue_refund", {"order_id": "ORD-1004", "amount": float("inf"), "reason": "late"}, "invalid_amount"),
        ("issue_refund", {"order_id": "ORD-1004", "amount": 25.0, "reason": "late"}, None),
        ("issue_refund", {"order_id": "ORD-1004", "amount": 25.01, "reason": "late"}, "amount_exceeds_total"),
        ("update_customer_email", {"customer_id": "CUST-999", "new_email": "a@b.com"}, "customer_not_found"),
        ("update_customer_email", {"customer_id": "CUST-101", "new_email": "not-an-email"}, "invalid_email"),
        ("update_customer_email", {"customer_id": "CUST-101", "new_email": "@"}, "invalid_email"),
        ("update_customer_email", {"customer_id": "CUST-101", "new_email": "a@b"}, "invalid_email"),
        ("update_customer_email", {"customer_id": "CUST-101", "new_email": "bad space@b.com"}, "invalid_email"),
        ("update_customer_email", {"customer_id": "CUST-101", "new_email": "a@b.com"}, None),
        ("run_python", {"code": "x" * 10_001}, "code_too_large"),
        ("run_python", {"code": "print(1)"}, None),
    ],
)
def test_validate_args_rules(tool: str, args: dict, expected: str | None) -> None:
    db = create_db()
    try:
        assert validate_args(tool, args, db) == expected
    finally:
        db.close()


def test_validate_args_checks_cumulative_refunds() -> None:
    db = create_db()
    try:
        issue_refund(db, "ORD-1004", 20.0, "partial")
        assert validate_args("issue_refund", {"order_id": "ORD-1004", "amount": 5.0, "reason": "rest"}, db) is None
        assert validate_args("issue_refund", {"order_id": "ORD-1004", "amount": 5.01, "reason": "over"}, db) == "amount_exceeds_total"
    finally:
        db.close()
