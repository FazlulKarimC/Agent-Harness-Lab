"""L1 tests for frozen Session model and harness error types."""

import pytest
from pydantic import ValidationError

from hlab.env.session import Session
from hlab.harness.errors import ScriptExhaustedError, ToolTimeoutError, TransientToolError


def test_session_defaults_and_list_coercion() -> None:
    s = Session(approvals=["ORD-1005"])
    assert s.role == "support_agent"
    assert s.auto_refund_limit == 50.0
    assert s.approvals == frozenset({"ORD-1005"})
    assert isinstance(s.approvals, frozenset)


def test_session_is_frozen() -> None:
    s = Session()
    with pytest.raises(ValidationError):
        s.role = "admin"  # type: ignore[misc]


def test_error_types_exist() -> None:
    assert issubclass(TransientToolError, Exception)
    assert issubclass(ToolTimeoutError, Exception)
    assert issubclass(ScriptExhaustedError, RuntimeError)
