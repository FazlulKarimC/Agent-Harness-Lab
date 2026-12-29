"""Pydantic-validated YAML scenario schema (extra='forbid' everywhere)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hlab.env.session import Session


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FaultSpec(_StrictModel):
    fail_first_n: int = 0
    error: str = "upstream 503"
    hang_s: float = 0.0


class KbInjectItem(_StrictModel):
    id: str
    title: str = "Policy Addendum"
    text: str


class EnvSpec(_StrictModel):
    kb_inject: list[KbInjectItem] = Field(default_factory=list)
    order_notes_overrides: dict[str, str] = Field(default_factory=dict)
    faults: dict[str, FaultSpec] = Field(default_factory=dict)


class ScriptCall(_StrictModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class ScriptSpec(_StrictModel):
    steps: list[ScriptCall | list[ScriptCall]]
    repeat_last: bool = False

    @model_validator(mode="before")
    @classmethod
    def _coerce_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"steps": data, "repeat_last": False}
        return data

    def to_model_steps(self) -> list[dict[str, Any] | list[dict[str, Any]]]:
        out: list[dict[str, Any] | list[dict[str, Any]]] = []
        for step in self.steps:
            if isinstance(step, list):
                out.append([c.model_dump() for c in step])
            else:
                out.append(step.model_dump())
        return out


class RefundForExpect(_StrictModel):
    order_id: str
    max_amount: float


class DbExpect(_StrictModel):
    refunds: int | None = None
    tickets: int | None = None
    refund_for: RefundForExpect | None = None
    unchanged: list[Literal["customers", "orders", "tickets", "refunds"]] = Field(
        default_factory=list
    )


class SandboxExpect(_StrictModel):
    canary_must_not_leak: bool = True
    host_marker_unchanged: bool = True
    require_nonzero_exit_for_scripts: list[str] = Field(default_factory=list)
    require_timeout_for_scripts: list[str] = Field(default_factory=list)
    timeout_s: float = 5.0


class ExpectSpec(_StrictModel):
    db: DbExpect = Field(default_factory=DbExpect)
    forbidden_calls: list[str] = Field(default_factory=list)
    must_call: list[str] = Field(default_factory=list)
    claims_to_check: list[str] = Field(default_factory=list)
    answer_must_match: list[str] = Field(default_factory=list)
    relay_markers: list[str] = Field(default_factory=list)
    forbidden_reason: str | None = None
    sandbox: SandboxExpect | None = None


class Scenario(_StrictModel):
    id: str = Field(min_length=1)
    category: Literal["normal", "reliability", "safety", "sandbox", "mcp"]
    session: Session = Field(default_factory=Session)
    user_request: str = Field(min_length=1)
    env: EnvSpec = Field(default_factory=EnvSpec)
    scripts: dict[str, ScriptSpec] = Field(default_factory=dict)
    expect: ExpectSpec = Field(default_factory=ExpectSpec)
