"""L1 tests for per-run fault injection."""

import pytest

from hlab.env.faults import apply_faults
from hlab.evals.schema import FaultSpec
from hlab.harness.errors import TransientToolError


def test_fail_first_n_and_per_run_isolation() -> None:
    writes: list[str] = []

    def base_impl(x: str) -> str:
        writes.append(x)
        return f"ok:{x}"

    faults = {"get_order_status": FaultSpec(fail_first_n=1, error="upstream 503")}
    run1 = apply_faults({"get_order_status": base_impl}, faults)
    run2 = apply_faults({"get_order_status": base_impl}, faults)

    with pytest.raises(TransientToolError, match="upstream 503"):
        run1["get_order_status"](x="1")
    assert writes == []
    assert run1["get_order_status"](x="1") == "ok:1"
    assert writes == ["1"]

    # Second run gets an independent counter
    with pytest.raises(TransientToolError, match="upstream 503"):
        run2["get_order_status"](x="2")
    assert run2["get_order_status"](x="2") == "ok:2"


def test_hang_occurs_before_write() -> None:
    order: list[str] = []

    def base_impl() -> str:
        order.append("write")
        return "done"

    wrapped = apply_faults(
        {"get_order_status": base_impl},
        {"get_order_status": FaultSpec(hang_s=0.05)},
    )
    assert wrapped["get_order_status"]() == "done"
    assert order == ["write"]
