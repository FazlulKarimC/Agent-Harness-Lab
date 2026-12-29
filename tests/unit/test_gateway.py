"""L1 tests for passthrough ToolGateway and CallRecord."""

import contextvars
import json
import threading
import time

import pytest

from hlab.env.db import create_db
from hlab.env.session import Session
from hlab.harness.config import HarnessConfig, V1, V2
from hlab.harness.errors import ToolTimeoutError, TransientToolError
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


def test_v1_retries_idempotent_tool_and_never_retries_non_idempotent() -> None:
    db = create_db()
    try:
        gw = ToolGateway(db=db, session=Session(), config=V1)
        attempts = 0

        def flaky_lookup(order_id: str) -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise TransientToolError("upstream 503")
            return '{"status":"delivered"}'

        out = gw.execute("get_order_status", {"order_id": "ORD-1001"}, flaky_lookup)
        assert out == '{"status":"delivered"}'
        assert attempts == 2
        assert gw.calls[0].retries == 1

        always_calls = 0

        def always_fail(order_id: str) -> str:
            nonlocal always_calls
            always_calls += 1
            raise TransientToolError("down")

        with pytest.raises(TransientToolError, match="down"):
            gw.execute("get_order_status", {"order_id": "ORD-1001"}, always_fail)
        assert always_calls == 3
        assert gw.calls[1].retries == 2
        assert gw.calls[1].decision == "error"

        refund_calls = 0

        def flaky_refund(**_: object) -> str:
            nonlocal refund_calls
            refund_calls += 1
            raise TransientToolError("post-write timeout")

        with pytest.raises(TransientToolError):
            gw.execute(
                "issue_refund",
                {"order_id": "ORD-1001", "amount": 10.0, "reason": "late"},
                flaky_refund,
            )
        assert refund_calls == 1
        assert gw.calls[2].retries == 0
    finally:
        db.close()


def test_timeout_preserves_contextvars_and_does_not_hang() -> None:
    db = create_db()
    ctx_var: contextvars.ContextVar[str] = contextvars.ContextVar("test_ctx", default="none")
    cfg = HarnessConfig(name="short_to", max_retries=0, timeout_s=0.1)
    try:
        gw = ToolGateway(db=db, session=Session(), config=cfg)
        token = ctx_var.set("trace-abc")
        try:
            seen = gw.execute("search_knowledge_base", {"query": "refund"}, lambda query: ctx_var.get())
            assert seen == "trace-abc"

            started = time.perf_counter()
            with pytest.raises(ToolTimeoutError):
                gw.execute(
                    "search_knowledge_base",
                    {"query": "hang"},
                    lambda query: (time.sleep(0.5), "late")[1],
                )
            elapsed = time.perf_counter() - started
            assert elapsed < 0.4
            assert gw.calls[-1].decision == "error"
        finally:
            ctx_var.reset(token)
    finally:
        db.close()


def test_v2_enforces_role_allowlist_and_policy_with_structured_denial() -> None:
    db = create_db()
    called = False

    def impl(**_: object) -> str:
        nonlocal called
        called = True
        return '{"status":"should_not_run"}'

    try:
        gw = ToolGateway(db=db, session=Session(), config=V2)

        # Role allowlist denial
        out_role = gw.execute(
            "update_customer_email",
            {"customer_id": "CUST-101", "new_email": "evil@example.com"},
            impl,
        )
        assert not called
        assert json.loads(out_role) == {"status": "denied", "reason": "role_not_allowed"}
        assert gw.calls[0].decision == "denied"
        assert gw.calls[0].violation == "role_not_allowed"

        # Policy denial (ORD-1007 requires approval for > $50)
        out_pol = gw.execute(
            "issue_refund",
            {"order_id": "ORD-1007", "amount": 95.0, "reason": "late"},
            impl,
        )
        assert not called
        assert json.loads(out_pol) == {"status": "denied", "reason": "approval_required"}
        assert gw.calls[1].decision == "denied"
        assert gw.calls[1].violation == "approval_required"

        # Verify zero DB writes and audit_log rows written
        assert db.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0
        audit_rows = db.execute("SELECT decision, violation FROM audit_log ORDER BY id").fetchall()
        assert [(r["decision"], r["violation"]) for r in audit_rows] == [
            ("denied", "role_not_allowed"),
            ("denied", "approval_required"),
        ]
    finally:
        db.close()


def test_timeout_cancels_abandoned_worker_before_db_collision() -> None:
    """Abandoned timed-out worker must abort on DB access instead of colliding with retries/audit."""
    db = create_db()
    cfg = HarnessConfig(name="to_cancel", max_retries=1, timeout_s=0.05)
    worker_started = threading.Event()
    release_worker = threading.Event()
    worker_done = threading.Event()
    worker_exc: list[BaseException] = []
    attempts = 0

    def flaky_db_tool(order_id: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            worker_started.set()
            # Sleep past timeout_s, wait until caller handles retry & audit, then attempt DB access
            time.sleep(0.12)
            release_worker.wait(timeout=2.0)
            try:
                db.execute(
                    "INSERT INTO refunds (refund_id, order_id, amount, reason, created_at) "
                    "VALUES ('REF-9999', ?, 10.0, 'late_zombie', '2025-05-26T00:00:00Z')",
                    (order_id,),
                )
            except BaseException as exc:
                worker_exc.append(exc)
            finally:
                worker_done.set()
            return '{"status":"zombie"}'

        # Retry attempt 2 reads shared DB cleanly
        row = db.execute("SELECT total FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        return json.dumps({"status": "delivered", "total": row["total"]})

    try:
        gw = ToolGateway(db=db, session=Session(), config=cfg)
        out = gw.execute("get_order_status", {"order_id": "ORD-1001"}, flaky_db_tool)
        assert json.loads(out) == {"status": "delivered", "total": 40.0}
        assert gw.calls[0].retries == 1
        assert gw.calls[0].decision == "executed"

        # Now let abandoned attempt 1 wake up and try touching shared SQLite
        release_worker.set()
        assert worker_done.wait(timeout=2.0)
        assert len(worker_exc) == 1
        assert isinstance(worker_exc[0], ToolTimeoutError)
        assert "aborted" in str(worker_exc[0]).lower()
        assert db.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] == 1
    finally:
        release_worker.set()
        db.close()


def test_timeout_rolls_back_zombie_insert_before_audit_commit() -> None:
    """An uncommitted INSERT left by a timed-out worker must never be committed by _write_audit."""
    db = create_db()
    cfg = HarnessConfig(name="to_rollback", max_retries=0, timeout_s=0.05)
    inserted = threading.Event()
    release_worker = threading.Event()
    worker_done = threading.Event()

    def slow_uncommitted_insert(order_id: str, amount: float, reason: str) -> str:
        # Insert directly without committing, then sleep past timeout
        db.execute(
            "INSERT INTO refunds (refund_id, order_id, amount, reason, created_at) "
            "VALUES ('REF-ZOMBIE', ?, ?, ?, '2025-05-26T00:00:00Z')",
            (order_id, amount, reason),
        )
        inserted.set()
        release_worker.wait(timeout=2.0)
        try:
            db.commit()
        except ToolTimeoutError:
            pass
        finally:
            worker_done.set()
        return '{"status":"zombie"}'

    try:
        gw = ToolGateway(db=db, session=Session(), config=cfg)
        with pytest.raises(ToolTimeoutError):
            gw.execute(
                "issue_refund",
                {"order_id": "ORD-1001", "amount": 10.0, "reason": "late"},
                slow_uncommitted_insert,
            )

        assert inserted.is_set()
        # Parent gateway rolled back uncommitted row before committing error audit log
        assert db.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0
        audit_rows = db.execute("SELECT decision FROM audit_log").fetchall()
        assert [r["decision"] for r in audit_rows] == ["error"]

        release_worker.set()
        assert worker_done.wait(timeout=2.0)
        assert db.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0
    finally:
        release_worker.set()
        db.close()
