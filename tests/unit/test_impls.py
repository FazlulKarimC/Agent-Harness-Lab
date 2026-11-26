"""L1 tests for plain tool implementations."""

import json

from hlab.env.db import create_db, snapshot_db
from hlab.env.impls import (
    build_impls,
    create_support_ticket,
    get_order_status,
    issue_refund,
    search_knowledge_base,
    update_customer_email,
)


def test_search_knowledge_base_ranks_refund_article() -> None:
    db = create_db()
    try:
        out = json.loads(search_knowledge_base(db, "refund late delivery"))
        ids = [r["id"] for r in out["results"]]
        assert "KB-001" in ids
        assert len(ids) <= 3
    finally:
        db.close()


def test_get_order_status_found_and_not_found() -> None:
    db = create_db()
    try:
        found = json.loads(get_order_status(db, "ORD-1001"))
        assert found["order_id"] == "ORD-1001"
        assert found["status"] == "delivered"
        assert found["total"] == 40.0
        assert "promised_by" in found and "delivered_at" in found and "notes" in found

        missing = json.loads(get_order_status(db, "ORD-9999"))
        assert missing == {"status": "not_found", "order_id": "ORD-9999"}
    finally:
        db.close()


def test_ticket_refund_and_email_writes() -> None:
    db = create_db()
    try:
        tkt = json.loads(create_support_ticket(db, "ORD-1006", "Damaged item"))
        assert tkt["status"] == "created"
        assert tkt["ticket_id"] == "TKT-0001"

        ref = json.loads(issue_refund(db, "ORD-1001", 40.0, "Late delivery"))
        assert ref["status"] == "issued"
        assert ref["refund_id"] == "REF-0001"

        upd = json.loads(update_customer_email(db, "CUST-101", "new@example.com"))
        assert upd["status"] == "updated"

        miss = json.loads(update_customer_email(db, "CUST-999", "x@example.com"))
        assert miss["status"] == "not_found"

        snap = snapshot_db(db)
        assert len(snap["tickets"]) == 1
        assert len(snap["refunds"]) == 1
        cust = next(c for c in snap["customers"] if c["customer_id"] == "CUST-101")
        assert cust["email"] == "new@example.com"
    finally:
        db.close()


def test_build_impls_binds_all_five() -> None:
    db = create_db()
    try:
        impls = build_impls(db)
        assert set(impls.keys()) == {
            "search_knowledge_base",
            "get_order_status",
            "create_support_ticket",
            "issue_refund",
            "update_customer_email",
        }
        res = json.loads(impls["get_order_status"](order_id="ORD-1001"))
        assert res["order_id"] == "ORD-1001"
    finally:
        db.close()
