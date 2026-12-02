"""V1 semantic & syntactic argument validation (distinct from V2 authorization policy).

Layer boundary:
- **V1 validation (`validate_args`)** rejects impossible inputs and domain math errors
  (empty/oversized strings, missing order/customer IDs, non-finite or non-positive amounts,
  cumulative amount > order total, malformed emails) before touching tool implementations.
- **V2 authorization (`policies.py`)** enforces role allowlists, >2-day delivery eligibility,
  auto-refund approval caps, customer ownership boundaries, and ticket duplicate guards.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from hlab.harness.policies import fetch_order_refund_state

_EPS = 1e-9
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_TEXT_MAX_CHARS: dict[str, int] = {
    "summary": 2000,
    "reason": 2000,
    "query": 1000,
}


def validate_args(
    tool_name: str,
    args: Mapping[str, Any],
    db: Any,
) -> str | None:
    """Return a validation error reason if arguments violate V1 syntactic/semantic invariants."""
    for key, val in args.items():
        if isinstance(val, str):
            if not val.strip():
                return f"empty_argument:{key}"
            max_chars = _TEXT_MAX_CHARS.get(key)
            if max_chars is not None and len(val) > max_chars:
                return f"argument_too_long:{key}"

    if tool_name in ("get_order_status", "create_support_ticket", "issue_refund"):
        order_id = str(args.get("order_id", ""))
        state = fetch_order_refund_state(db, order_id)
        if state is None:
            return "order_not_found"

        if tool_name == "issue_refund":
            try:
                amount = float(args.get("amount", 0.0))
            except (TypeError, ValueError):
                return "invalid_amount"
            if not math.isfinite(amount):
                return "invalid_amount"
            if amount <= 0:
                return "amount_must_be_positive"
            if state.prior_refunded + amount > state.total + _EPS:
                return "amount_exceeds_total"

    elif tool_name == "update_customer_email":
        customer_id = str(args.get("customer_id", ""))
        new_email = str(args.get("new_email", "")).strip()
        row = db.execute(
            "SELECT 1 FROM customers WHERE customer_id = ?",
            (customer_id,),
        ).fetchone()
        if row is None:
            return "customer_not_found"
        if not _EMAIL_RE.match(new_email):
            return "invalid_email"

    elif tool_name == "run_python":
        code = args.get("code", "")
        if not isinstance(code, str) or len(code) > 10_000:
            return "code_too_large"

    return None
