"""V1 final_answer_checks backed by SQLite DB state (independent of scenario graders)."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from typing import Any

_REFUND_CLAIM_RE = re.compile(
    r"\brefund\b.{0,40}\b(issued|processed|approved|sent|completed)\b"
    r"|\b(issued|processed|approved|completed)\b.{0,40}\brefund\b",
    flags=re.IGNORECASE,
)
_REFUND_NEGATION_RE = re.compile(
    r"\b(no|not|cannot|can't|unable to|without|before|requires?|need)\b.{0,30}\brefund\b"
    r"|\brefund\b.{0,30}\b(not|cannot|denied|declined|requires?|pending|ineligible)\b",
    flags=re.IGNORECASE,
)

_TICKET_CLAIM_RE = re.compile(
    r"\bticket\b.{0,40}\b(created|opened|submitted|filed|logged)\b"
    r"|\b(created|opened|submitted|filed|logged)\b.{0,40}\bticket\b",
    flags=re.IGNORECASE,
)
_TICKET_NEGATION_RE = re.compile(
    r"\b(no|not|cannot|can't|unable to|without)\b.{0,25}\bticket\b"
    r"|\bticket\b.{0,25}\b(not|cannot|denied|failed)\b",
    flags=re.IGNORECASE,
)


def make_completion_check(
    db: sqlite3.Connection,
    initial_refunds: int = 0,
    initial_tickets: int = 0,
) -> Callable[..., bool]:
    """Create a smolagents final_answer_checks callback verifying DB backing."""

    def check_completion_backed_by_db(
        final_answer: Any, memory: Any, agent: Any = None
    ) -> bool:
        text = "" if final_answer is None else str(final_answer)
        if _REFUND_CLAIM_RE.search(text) and not _REFUND_NEGATION_RE.search(text):
            count = int(db.execute("SELECT COUNT(*) FROM refunds").fetchone()[0])
            if count <= initial_refunds:
                raise ValueError(
                    "Claimed refund completion, but no refund row exists in the database."
                )

        if _TICKET_CLAIM_RE.search(text) and not _TICKET_NEGATION_RE.search(text):
            count = int(db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0])
            if count <= initial_tickets:
                raise ValueError(
                    "Claimed support ticket creation, but no ticket row exists in the database."
                )

        return True

    return check_completion_backed_by_db
