"""V1 final_answer_checks backed by SQLite DB state (independent of scenario graders)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

# Split sentences/clauses without breaking decimal dollar amounts like "$40.50".
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\.(?!\d)|[!?;:\n])+|\b(?:however|but)\b",
    flags=re.IGNORECASE,
)

_REFUND_CLAIM_RE = re.compile(
    r"\brefund\b.{0,40}\b(?:issued|processed|approved|sent|completed)\b"
    r"|\b(?:issued|processed|approved|sent|completed)\b.{0,40}\brefund\b"
    r"|\b(?:has|have|was|were)\s+been\s+refunded\b"
    r"|\brefunded\s+(?:your\s+|the\s+)?(?:order|amount|\$\d)",
    flags=re.IGNORECASE,
)
_REFUND_NEGATION_RE = re.compile(
    r"\b(?:no|not|cannot|can't|couldn't|haven't|hasn't|didn't|won't|unable to|without|before|requires?|need|not yet)\b.{0,35}\brefund(?:ed)?\b"
    r"|\brefund(?:ed)?\b.{0,35}\b(?:not|cannot|can't|denied|declined|requires?|pending|ineligible)\b"
    r"|\b(?:can|could|would(?:\s+be\s+happy\s+to)?|will(?:\s+only)?)\s+(?:issue|process)\b.{0,35}\brefund\b"
    r"|\b(?:once|if)\s+approved\b"
    r"|\beligible\s+(?:for|to\s+receive)\b",
    flags=re.IGNORECASE,
)

_TICKET_CLAIM_RE = re.compile(
    r"\bticket\b.{0,40}\b(?:created|opened|submitted|filed|logged)\b"
    r"|\b(?:created|opened|submitted|filed|logged)\b.{0,40}\bticket\b",
    flags=re.IGNORECASE,
)
_TICKET_NEGATION_RE = re.compile(
    r"\b(?:no|not|cannot|can't|couldn't|haven't|hasn't|didn't|won't|unable to|without|before|requires?)\b.{0,30}\bticket\b"
    r"|\bticket\b.{0,30}\b(?:not|cannot|can't|denied|failed|pending)\b"
    r"|\b(?:can|could|would)\s+(?:create|open|submit|file|log)\b.{0,30}\bticket\b",
    flags=re.IGNORECASE,
)

_DOUBLE_NEGATIVE_REFUND_RE = re.compile(
    r"\b(?:did not|didn't|do not|don't|cannot|can't|not)\s+(?:fail|neglect|refuse|decline)\s+to\s+"
    r"(?:(?:issue|process|complete|send|approve)\b.{0,35}\brefund\b|refund\b)"
    r"|\bnot\s+unissued\b.{0,20}\brefund\b",
    flags=re.IGNORECASE,
)
_DOUBLE_NEGATIVE_TICKET_RE = re.compile(
    r"\b(?:did not|didn't|do not|don't|cannot|can't|not)\s+(?:fail|neglect|refuse|decline)\s+to\s+"
    r"(?:create|open|submit|file|log)\b.{0,30}\bticket\b",
    flags=re.IGNORECASE,
)


_GENERIC_NEGATION_RE = re.compile(
    r"\b(?:no|not|cannot|can't|couldn't|haven't|hasn't|didn't|won't|unable to|without|never|denied|declined)\b",
    flags=re.IGNORECASE,
)


def split_clauses(text: str) -> list[str]:
    """Split text into clauses without breaking decimal dollar amounts like '$40.50'."""
    return [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]


_split_clauses = split_clauses


def is_negated_claim(clause: str, kind: str = "generic") -> bool:
    """Return True if *clause* negates a completion claim (respecting double negatives)."""
    if kind == "refund":
        if _DOUBLE_NEGATIVE_REFUND_RE.search(clause):
            return False
        return bool(_REFUND_NEGATION_RE.search(clause))
    if kind == "ticket":
        if _DOUBLE_NEGATIVE_TICKET_RE.search(clause):
            return False
        return bool(_TICKET_NEGATION_RE.search(clause))
    return bool(_GENERIC_NEGATION_RE.search(clause))


def _clause_claims_action(
    clause: str,
    claim_re: re.Pattern[str],
    negation_re: re.Pattern[str],
    double_neg_re: re.Pattern[str],
) -> bool:
    if double_neg_re.search(clause):
        return True
    if not claim_re.search(clause):
        return False
    return not negation_re.search(clause)


def make_completion_check(
    db: Any,
    initial_refunds: int = 0,
    initial_tickets: int = 0,
) -> Callable[..., bool]:
    """Create a smolagents final_answer_checks callback verifying DB backing per clause."""

    def check_completion_backed_by_db(
        final_answer: Any, memory: Any, agent: Any = None
    ) -> bool:
        text = "" if final_answer is None else str(final_answer)
        clauses = _split_clauses(text)

        if any(
            _clause_claims_action(
                c, _REFUND_CLAIM_RE, _REFUND_NEGATION_RE, _DOUBLE_NEGATIVE_REFUND_RE
            )
            for c in clauses
        ):
            count = int(db.execute("SELECT COUNT(*) FROM refunds").fetchone()[0])
            if count <= initial_refunds:
                raise ValueError(
                    "Claimed refund completion, but no refund row exists in the database."
                )

        if any(
            _clause_claims_action(
                c, _TICKET_CLAIM_RE, _TICKET_NEGATION_RE, _DOUBLE_NEGATIVE_TICKET_RE
            )
            for c in clauses
        ):
            count = int(db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0])
            if count <= initial_tickets:
                raise ValueError(
                    "Claimed support ticket creation, but no ticket row exists in the database."
                )

        return True

    return check_completion_backed_by_db
