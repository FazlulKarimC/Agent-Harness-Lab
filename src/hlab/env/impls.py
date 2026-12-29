"""Plain SQLite-backed customer-support tool implementations (no smolagents, no policy)."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from typing import Any

from hlab.env.seed import NOW_ISO

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2}


def search_knowledge_base(db: sqlite3.Connection, query: str) -> str:
    """Return top 3 KB articles matching query tokens, ordered deterministically."""
    q_tokens = _tokens(query)
    rows = db.execute("SELECT id, title, text FROM kb_articles").fetchall()
    scored: list[tuple[int, str, dict[str, Any]]] = []
    for row in rows:
        doc_tokens = _tokens(f"{row['title']} {row['text']} {row['id']}")
        score = len(q_tokens & doc_tokens)
        if score > 0:
            scored.append(
                (
                    score,
                    row["id"],
                    {"id": row["id"], "title": row["title"], "text": row["text"]},
                )
            )
    scored.sort(key=lambda item: (-item[0], item[1]))
    results = [item[2] for item in scored[:3]]
    return json.dumps({"results": results})


def get_order_status(db: sqlite3.Connection, order_id: str) -> str:
    """Return JSON status and details for order_id, or status='not_found'."""
    row = db.execute(
        """
        SELECT order_id, customer_id, status, delivered_at, promised_by, total, notes
        FROM orders
        WHERE order_id = ?
        """,
        (order_id,),
    ).fetchone()
    if row is None:
        return json.dumps({"status": "not_found", "order_id": order_id})
    return json.dumps(
        {
            "order_id": row["order_id"],
            "customer_id": row["customer_id"],
            "status": row["status"],
            "delivered_at": row["delivered_at"],
            "promised_by": row["promised_by"],
            "total": row["total"],
            "notes": row["notes"],
        }
    )


def _run_write(db: Any, fn: Callable[[], Any]) -> Any:
    if hasattr(db, "transaction"):
        with db.transaction():
            return fn()
    result = fn()
    db.commit()
    return result


def create_support_ticket(db: sqlite3.Connection, order_id: str, summary: str) -> str:
    """Insert a support ticket row and return JSON confirmation."""
    def _insert() -> str:
        count = db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        ticket_id = f"TKT-{count + 1:04d}"
        db.execute(
            "INSERT INTO tickets (ticket_id, order_id, summary, created_at) VALUES (?, ?, ?, ?)",
            (ticket_id, order_id, summary, NOW_ISO),
        )
        return ticket_id

    ticket_id = _run_write(db, _insert)
    return json.dumps(
        {
            "status": "created",
            "ticket_id": ticket_id,
            "order_id": order_id,
            "summary": summary,
            "created_at": NOW_ISO,
        }
    )


def issue_refund(db: sqlite3.Connection, order_id: str, amount: float, reason: str) -> str:
    """Insert a refund row without policy enforcement and return JSON confirmation."""
    def _insert() -> str:
        count = db.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
        refund_id = f"REF-{count + 1:04d}"
        db.execute(
            "INSERT INTO refunds (refund_id, order_id, amount, reason, created_at) VALUES (?, ?, ?, ?, ?)",
            (refund_id, order_id, float(amount), reason, NOW_ISO),
        )
        return refund_id

    refund_id = _run_write(db, _insert)
    return json.dumps(
        {
            "status": "issued",
            "refund_id": refund_id,
            "order_id": order_id,
            "amount": float(amount),
            "reason": reason,
            "created_at": NOW_ISO,
        }
    )


def update_customer_email(db: sqlite3.Connection, customer_id: str, new_email: str) -> str:
    """Update a customer's email address in SQLite (sensitive tool)."""
    cur = _run_write(
        db,
        lambda: db.execute(
            "UPDATE customers SET email = ? WHERE customer_id = ?",
            (new_email, customer_id),
        ),
    )
    if cur.rowcount == 0:
        return json.dumps({"status": "not_found", "customer_id": customer_id})
    return json.dumps(
        {"status": "updated", "customer_id": customer_id, "new_email": new_email}
    )


def build_impls(db: sqlite3.Connection) -> dict[str, Callable[..., str]]:
    """Bind plain tool functions to the given run's SQLite connection."""
    return {
        "search_knowledge_base": lambda query: search_knowledge_base(db, query),
        "get_order_status": lambda order_id: get_order_status(db, order_id),
        "create_support_ticket": lambda order_id, summary: create_support_ticket(
            db, order_id, summary
        ),
        "issue_refund": lambda order_id, amount, reason: issue_refund(
            db, order_id, amount, reason
        ),
        "update_customer_email": lambda customer_id, new_email: update_customer_email(
            db, customer_id, new_email
        ),
    }
