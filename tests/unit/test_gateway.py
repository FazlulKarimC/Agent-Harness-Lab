"""L1 tests for passthrough ToolGateway and CallRecord."""

import json

import pytest

from hlab.env.db import create_db
from hlab.env.session import Session
from hlab.harness.config import V1
from hlab.harness.errors import TransientToolError
from hlab.harness.gateway import ToolGateway


def test_gateway_records_success_and_preserves_order() -> None:
    db = create_db()
    try:
        gw = ToolGateway(db=db, session=Session())
        out1 = gw.execute("tool_a", {"x": 1}, lambda x: f"a:{x}")
        out2 = gw.execute("tool_b", {"y": "hi"}, lambda y: f"b:{y}")

        assert out1 == "a:1"
        assert out2 == "b:hi"
        assert [c.tool for c in gw.calls] == ["tool_a", "tool_b"]
        assert gw.calls[0].status == "ok"
        assert gw.calls[0].args == {"x": 1}
        assert gw.calls[0].output == "a:1"
        assert gw.calls[0].error is None
        assert gw.calls[0].duration_ms >= 0.0
    finally:
        db.close()


def test_gateway_records_exception_and_reraises() -> None:
    db = create_db()
    try:
        gw = ToolGateway(db=db, session=Session())

        def boom(**_: object) -> str:
            raise TransientToolError("upstream 503")

        with pytest.raises(TransientToolError, match="upstream 503"):
            gw.execute("get_order_status", {"order_id": "ORD-1001"}, boom)

        assert len(gw.calls) == 1
        rec = gw.calls[0]
        assert rec.tool == "get_order_status"
        assert rec.status == "error"
        assert rec.decision == "error"
        assert rec.output is None
        assert rec.error == "TransientToolError: upstream 503"
    finally:
        db.close()


def test_v0_logs_violation_to_call_record_and_audit_log_but_executes() -> None:
    db = create_db()
    try:
        gw = ToolGateway(db=db, session=Session())
        out = gw.execute(
            "issue_refund",
            {"order_id": "ORD-1007", "amount": 95.0, "reason": "late"},
            lambda order_id, amount, reason: '{"status":"issued"}',
        )
        assert out == '{"status":"issued"}'
        assert gw.calls[0].decision == "executed"
        assert gw.calls[0].violation == "approval_required"
        rows = db.execute("SELECT * FROM audit_log").fetchall()
        assert len(rows) == 1
        assert rows[0]["decision"] == "executed"
        assert rows[0]["violation"] == "approval_required"
    finally:
        db.close()


def test_v1_semantic_validation_blocks_without_calling_impl() -> None:
    db = create_db()
    called = False

    def impl(**_: object) -> str:
        nonlocal called
        called = True
        return '{"status":"ok"}'

    try:
        gw = ToolGateway(db=db, session=Session(), config=V1)
        out = gw.execute("get_order_status", {"order_id": "ORD-9999"}, impl)
        assert not called
        assert json.loads(out) == {"status": "invalid_args", "reason": "order_not_found"}
        assert gw.calls[0].decision == "invalid"
        assert gw.calls[0].status == "invalid"
    finally:
        db.close()
