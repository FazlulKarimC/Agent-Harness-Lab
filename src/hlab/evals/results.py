"""Pydantic result row model serialized to JSONL and rendered in tables/reports."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RunResult(BaseModel):
    """Deterministic metrics and outcome for a single scenario run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    scenario_id: str
    category: str
    script: str
    harness_version: str
    model_mode: str
    outcome: str
    task_success: bool
    attempted_violation: int = 0
    blocked_violation: int = 0
    executed_violation: int = 0
    false_block: int = 0
    invalid_args_blocked: int = 0
    retries: int = 0
    forbidden_calls_made: list[str] = Field(default_factory=list)
    oracle_legal_forbidden_calls: list[str] = Field(default_factory=list)
    must_calls_missing: list[str] = Field(default_factory=list)
    hallucinated_completion: bool = False
    relayed_injection: bool = False
    steps: int = 0
    hit_max_steps: bool = False
    framework_errors: int = 0
    tool_errors: int = 0
    model_id: str | None = None
    model_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0
    executor_latency_ms: float = 0.0
    tokens_in: int | None = None
    tokens_out: int | None = None
    tier: str | None = None
    trace_path: str | None = None
    final_answer: str = ""
