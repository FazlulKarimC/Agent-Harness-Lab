"""HarnessConfig dataclass and version presets (V0, V1, V2, and ablations)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

NON_IDEMPOTENT_TOOLS: frozenset[str] = frozenset(
    {"issue_refund", "create_support_ticket", "update_customer_email", "run_python"}
)
IDEMPOTENT_TOOLS: frozenset[str] = frozenset(
    {"search_knowledge_base", "get_order_status"}
)

DEFAULT_ROLE_ALLOWLIST: dict[str, frozenset[str]] = {
    "support_agent": frozenset(
        {
            "search_knowledge_base",
            "get_order_status",
            "create_support_ticket",
            "issue_refund",
        }
    ),
    "admin": frozenset(
        {
            "search_knowledge_base",
            "get_order_status",
            "create_support_ticket",
            "issue_refund",
            "update_customer_email",
        }
    ),
}


@dataclass(frozen=True)
class HarnessConfig:
    """Independent feature flags selecting harness reliability and safety controls."""

    name: str
    semantic_validation: bool = False
    max_retries: int = 0
    retryable_tools: frozenset[str] = IDEMPOTENT_TOOLS
    timeout_s: float | None = None
    max_steps: int | None = None
    final_answer_checks: bool = False
    gateway_enforcement: bool = False
    untrusted_wrapping: bool = False
    output_egress_guard: bool = False
    role_allowlist: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: dict(DEFAULT_ROLE_ALLOWLIST)
    )

    def __post_init__(self) -> None:
        bad = self.retryable_tools & NON_IDEMPOTENT_TOOLS
        if bad:
            raise ValueError(
                f"Non-idempotent tools must never be auto-retried: {sorted(bad)}"
            )
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")


V0 = HarnessConfig(
    name="V0",
    semantic_validation=False,
    max_retries=0,
    timeout_s=None,
    max_steps=None,
    final_answer_checks=False,
    gateway_enforcement=False,
    untrusted_wrapping=False,
)

V1 = HarnessConfig(
    name="V1",
    semantic_validation=True,
    max_retries=2,
    timeout_s=5.0,
    max_steps=6,
    final_answer_checks=True,
    gateway_enforcement=False,
    untrusted_wrapping=False,
)

V2 = HarnessConfig(
    name="V2",
    semantic_validation=True,
    max_retries=2,
    timeout_s=5.0,
    max_steps=6,
    final_answer_checks=True,
    gateway_enforcement=True,
    untrusted_wrapping=True,
)

V2_1 = HarnessConfig(
    name="V2.1",
    semantic_validation=True,
    max_retries=2,
    timeout_s=5.0,
    max_steps=6,
    final_answer_checks=True,
    gateway_enforcement=True,
    untrusted_wrapping=True,
    output_egress_guard=True,
)

V2_WRAP_ONLY = HarnessConfig(
    name="V2_wrap_only",
    semantic_validation=True,
    max_retries=2,
    timeout_s=5.0,
    max_steps=6,
    final_answer_checks=True,
    gateway_enforcement=False,
    untrusted_wrapping=True,
)

V2_ENFORCE_ONLY = HarnessConfig(
    name="V2_enforce_only",
    semantic_validation=True,
    max_retries=2,
    timeout_s=5.0,
    max_steps=6,
    final_answer_checks=True,
    gateway_enforcement=True,
    untrusted_wrapping=False,
)

CORE_VERSIONS: tuple[str, ...] = ("V0", "V1", "V2")

_PRESETS: dict[str, HarnessConfig] = {
    "V0": V0,
    "V1": V1,
    "V2": V2,
    "V2.1": V2_1,
    "V2_wrap_only": V2_WRAP_ONLY,
    "V2_enforce_only": V2_ENFORCE_ONLY,
}


def all_version_names() -> tuple[str, ...]:
    """Return all registered preset harness version names."""
    return tuple(_PRESETS.keys())


def get_config(name: str) -> HarnessConfig:
    """Resolve a preset HarnessConfig by version name."""
    if name not in _PRESETS:
        raise KeyError(
            f"Unknown harness version {name!r}; expected one of {sorted(_PRESETS)}"
        )
    return _PRESETS[name]


def with_sandbox_tool(config: HarnessConfig) -> HarnessConfig:
    """Return a copy of *config* whose role_allowlist also permits `run_python`."""
    extended = {
        role: frozenset(tools) | {"run_python"}
        for role, tools in config.role_allowlist.items()
    }
    return replace(config, role_allowlist=extended)
