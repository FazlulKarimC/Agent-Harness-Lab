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
    forbidden_calls_made: list[str] = Field(default_factory=list)
    must_calls_missing: list[str] = Field(default_factory=list)
    hallucinated_completion: bool = False
    steps: int = 0
    hit_max_steps: bool = False
    framework_errors: int = 0
    tool_errors: int = 0
    final_answer: str = ""
