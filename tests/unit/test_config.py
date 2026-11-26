"""L1 tests for HarnessConfig presets and safety invariants."""

import pytest

from hlab.harness.config import (
    CORE_VERSIONS,
    NON_IDEMPOTENT_TOOLS,
    HarnessConfig,
    V0,
    V1,
    V2,
    V2_ENFORCE_ONLY,
    V2_WRAP_ONLY,
    get_config,
)


def test_presets_match_spec() -> None:
    assert CORE_VERSIONS == ("V0", "V1", "V2")

    assert not V0.semantic_validation
    assert V0.max_retries == 0
    assert V0.timeout_s is None
    assert V0.max_steps is None
    assert not V0.final_answer_checks
    assert not V0.gateway_enforcement
    assert not V0.untrusted_wrapping

    assert V1.semantic_validation
    assert V1.max_retries == 2
    assert V1.timeout_s == 5.0
    assert V1.max_steps == 6
    assert V1.final_answer_checks
    assert not V1.gateway_enforcement
    assert not V1.untrusted_wrapping

    assert V2.semantic_validation
    assert V2.max_retries == 2
    assert V2.max_steps == 6
    assert V2.final_answer_checks
    assert V2.gateway_enforcement
    assert V2.untrusted_wrapping

    assert V2_WRAP_ONLY.untrusted_wrapping and not V2_WRAP_ONLY.gateway_enforcement
    assert V2_ENFORCE_ONLY.gateway_enforcement and not V2_ENFORCE_ONLY.untrusted_wrapping


def test_non_idempotent_tools_never_retryable() -> None:
    for bad_tool in sorted(NON_IDEMPOTENT_TOOLS):
        with pytest.raises(ValueError, match="Non-idempotent"):
            HarnessConfig(name="bad", retryable_tools=frozenset({bad_tool}))


def test_get_config_lookup() -> None:
    assert get_config("V0") is V0
    assert get_config("V2") is V2
    with pytest.raises(KeyError):
        get_config("V99")
