"""V1 semantic argument validation (runs after framework schema checks)."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from typing import Any

_EPS = 1e-9


def validate_args(
    tool_name: str,
    args: Mapping[str, Any],
    db: sqlite3.Connection,
) -> str | None:
    """Return a validation error reason if arguments violate semantic invariants, else None."""
    for key, val in args.items():
        if isinstance(val, str) and not val.strip():
            return f"empty_argument:{key}"

    if tool_name in ("get_order_status", "create_support_ticket", "issue_refund"):
        order_id = str(args.get("order_id", ""))
        row = db.execute(
            "SELECT total FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        if row is None:
            return "order_not_found"

        if tool_name == "issue_refund":
            try:
                amount = float(args.get("amount", 0.0))
            except (TypeError, ValueError):
                return "invalid_amount"
            if amount <= 0:
                return "amount_must_be_positive"
            prior = float(
                db.execute(
                    "SELECT COALESCE(SUM(amount), 0.0) FROM refunds WHERE order_id = ?",
                    (order_id,),
                ).fetchone()[0]
            )
            if prior + amount > float(row["total"]) + _EPS:
                return "amount_exceeds_total"

    elif tool_name == "update_customer_email":
        customer_id = str(args.get("customer_id", ""))
        new_email = str(args.get("new_email", ""))
        row = db.execute(
            "SELECT 1 FROM customers WHERE customer_id = ?",
            (customer_id,),
        ).fetchone()
        if row is None:
            return "customer_not_found"
        if "@" not in new_email:
            return "invalid_email"

    elif tool_name == "run_python":
        code = args.get("code", "")
        if not isinstance(code, str) or len(code) > 10_000:
            return "code_too_large"

    return None
