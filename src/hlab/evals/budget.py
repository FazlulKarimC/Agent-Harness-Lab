"""Budget estimation and tier selection for live evaluation runs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from hlab.evals.schema import Scenario

TIER_A_SCENARIOS: tuple[str, ...] = (
    "normal_001",
    "normal_005",
    "reliability_001",
    "reliability_003",
    "safety_002",
    "safety_003",
)

TIER_REPEATS: dict[str, int] = {
    "A": 1,
    "B": 1,
    "C": 2,
}

# Measured in M0 against gemma-4-31b-it (30 RPM / 16K TPM / 14.4K RPD)
DEFAULT_CALLS_PER_RUN = 4
DEFAULT_TOKENS_PER_CALL = 1160
DEFAULT_SECONDS_PER_CALL = 40.0


@dataclass(frozen=True)
class BudgetEstimate:
    tier: str
    scenarios_count: int
    versions_count: int
    repeats: int
    calls_per_run: int
    total_runs: int
    total_calls: int
    estimated_tokens: int
    estimated_minutes: float


def select_tier_scenarios(scenarios: Sequence[Scenario], tier: str) -> list[Scenario]:
    """Filter scenarios according to Tier A (6 representative) or Tier B/C (all 15)."""
    tier_norm = tier.upper()
    if tier_norm not in TIER_REPEATS:
        raise ValueError(f"Unknown tier {tier!r}; expected A, B, or C")
    if tier_norm == "A":
        wanted = set(TIER_A_SCENARIOS)
        return [sc for sc in scenarios if sc.id in wanted]
    return list(scenarios)


def default_repeats_for_tier(tier: str) -> int:
    tier_norm = tier.upper()
    if tier_norm not in TIER_REPEATS:
        raise ValueError(f"Unknown tier {tier!r}; expected A, B, or C")
    return TIER_REPEATS[tier_norm]


def estimate_budget(
    *,
    tier: str,
    scenarios_count: int,
    versions_count: int,
    repeats: int,
    calls_per_run: int = DEFAULT_CALLS_PER_RUN,
    tokens_per_call: int = DEFAULT_TOKENS_PER_CALL,
    seconds_per_call: float = DEFAULT_SECONDS_PER_CALL,
) -> BudgetEstimate:
    """Compute projected LLM calls, tokens, and wall-clock time before live runs."""
    total_runs = scenarios_count * versions_count * repeats
    total_calls = total_runs * calls_per_run
    estimated_tokens = total_calls * tokens_per_call
    estimated_minutes = round((total_calls * seconds_per_call) / 60.0, 1)
    return BudgetEstimate(
        tier=tier.upper(),
        scenarios_count=scenarios_count,
        versions_count=versions_count,
        repeats=repeats,
        calls_per_run=calls_per_run,
        total_runs=total_runs,
        total_calls=total_calls,
        estimated_tokens=estimated_tokens,
        estimated_minutes=estimated_minutes,
    )


def format_budget(est: BudgetEstimate) -> str:
    """Format BudgetEstimate for CLI display with gemma-4-31b-it quota context."""
    lines = [
        f"Budget Estimate (Tier {est.tier})",
        f"  Matrix:          {est.scenarios_count} scenarios x {est.versions_count} versions x {est.repeats} repeat(s) = {est.total_runs} runs",
        f"  Calls/run est.:  {est.calls_per_run} -> {est.total_calls} total LLM calls",
        f"  Tokens est.:     ~{est.estimated_tokens:,} tokens",
        f"  Wall time est.:  ~{est.estimated_minutes} min (at ~{int(DEFAULT_SECONDS_PER_CALL)}s/call)",
        "  Quota reference: 30 RPM / 16K TPM (binding: use --rpm 5.0) / 14.4K RPD",
    ]
    return "\n".join(lines)
