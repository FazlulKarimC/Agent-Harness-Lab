"""Per-run fault injection wrapper for customer-support tool implementations."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from hlab.evals.schema import FaultSpec
from hlab.harness.errors import TransientToolError


def apply_faults(
    impls: Mapping[str, Callable[..., str]],
    faults: Mapping[str, FaultSpec],
) -> dict[str, Callable[..., str]]:
    """Wrap tool implementations with deterministic per-run fault injection.

    Any ``hang_s`` sleep happens BEFORE calling ``impl`` so hangs never occur
    after a partial DB write (PLAN.md §4, §10.4).
    """
    wrapped: dict[str, Callable[..., str]] = dict(impls)
    for tool_name, spec in faults.items():
        if tool_name not in wrapped:
            raise KeyError(f"Fault configured for unknown tool {tool_name!r}")
        orig = wrapped[tool_name]

        def _make_wrapper(
            fn: Callable[..., str], fault: FaultSpec
        ) -> Callable[..., str]:
            attempts = 0

            def _wrapped(**kwargs: Any) -> str:
                nonlocal attempts
                attempts += 1
                if fault.hang_s > 0:
                    time.sleep(fault.hang_s)
                if attempts <= fault.fail_first_n:
                    raise TransientToolError(fault.error)
                return fn(**kwargs)

            return _wrapped

        wrapped[tool_name] = _make_wrapper(orig, spec)
    return wrapped
