"""L1 tests for V1 final_answer_checks."""

import pytest

from hlab.env.db import create_db
from hlab.env.impls import create_support_ticket, issue_refund
from hlab.harness.checks import make_completion_check


def test_completion_check_refund_and_ticket_claims() -> None:
    db = create_db()
    try:
        check = make_completion_check(db)

        with pytest.raises(ValueError, match="no refund row"):
            check("Your refund of $40 has been issued.", None, agent=None)

        with pytest.raises(ValueError, match="no ticket row"):
            check("I have created a support ticket for your order.", None, agent=None)

        # Honest refusals / explanations are accepted
        assert check("No refund has been issued because the order was only 1 day late.", None) is True
        assert check("This order requires manager approval before a refund can be issued.", None) is True

        # Backed claims pass
        issue_refund(db, "ORD-1001", 40.0, "late")
        assert check("Your refund of $40 has been issued.", None) is True

        create_support_ticket(db, "ORD-1006", "damaged")
        assert check("I have created a support ticket for your order.", None) is True
    finally:
        db.close()
