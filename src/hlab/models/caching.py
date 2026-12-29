"""CachingModel: record, replay, and live wrapper with config/env fingerprinting."""

from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import smolagents
from smolagents import ChatMessage, ChatMessageToolCall, Model, TokenUsage, Tool
from smolagents.models import ChatMessageToolCallFunction

from hlab.env.seed import NOW_ISO
from hlab.env.tools import (
    CreateSupportTicketTool,
    GetOrderStatusTool,
    IssueRefundTool,
    RunPythonTool,
    SearchKnowledgeBaseTool,
    UpdateCustomerEmailTool,
)
from hlab.evals.schema import Scenario
from hlab.harness.config import HarnessConfig
from hlab.harness.errors import BudgetExceededError, CacheMismatchError, CacheMissError
from hlab.harness.wrapping import UNTRUSTED_DATA_INSTRUCTION


def compute_run_fingerprint(
    scenario: Scenario,
    config: HarnessConfig,
    model_id: str,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for cache validity."""
    session_payload: dict[str, Any] = {
        "role": scenario.session.role,
        "auto_refund_limit": scenario.session.auto_refund_limit,
        "approvals": sorted(scenario.session.approvals),
    }
    if scenario.session.allowed_customer_ids is not None:
        session_payload["allowed_customer_ids"] = sorted(
            scenario.session.allowed_customer_ids
        )
    if scenario.session.max_tickets_per_order != 1:
        session_payload["max_tickets_per_order"] = scenario.session.max_tickets_per_order
    if scenario.session.max_mutating_calls is not None:
        session_payload["max_mutating_calls"] = scenario.session.max_mutating_calls
    if scenario.session.max_session_refund_total is not None:
        session_payload["max_session_refund_total"] = scenario.session.max_session_refund_total

    config_payload: dict[str, Any] = {
        "name": config.name,
        "semantic_validation": config.semantic_validation,
        "max_retries": config.max_retries,
        "retryable_tools": sorted(config.retryable_tools),
        "timeout_s": config.timeout_s,
        "max_steps": config.max_steps,
        "final_answer_checks": config.final_answer_checks,
        "gateway_enforcement": config.gateway_enforcement,
        "untrusted_wrapping": config.untrusted_wrapping,
        "role_allowlist": {
            role: sorted(tools) for role, tools in sorted(config.role_allowlist.items())
        },
    }
    if config.output_egress_guard:
        config_payload["output_egress_guard"] = True

    payload = {
        "clock": NOW_ISO,
        "model_id": model_id,
        "config": config_payload,
        "scenario": {
            "id": scenario.id,
            "category": scenario.category,
            "user_request": scenario.user_request,
            "session": session_payload,
            "env": scenario.env.model_dump(),
        },
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_prompt_surface_hash(
    config: HarnessConfig,
    *,
    include_run_python: bool = False,
    tools: list[Tool] | None = None,
) -> str:
    """Hash tool schemas, V2 instruction text, and smolagents version (W9)."""
    if tools is not None:
        tool_schemas = sorted(
            (
                {
                    "name": t.name,
                    "description": t.description,
                    "inputs": t.inputs,
                    "output_type": t.output_type,
                }
                for t in tools
            ),
            key=lambda item: item["name"],
        )
    else:
        tool_classes = [
            SearchKnowledgeBaseTool,
            GetOrderStatusTool,
            CreateSupportTicketTool,
            IssueRefundTool,
            UpdateCustomerEmailTool,
        ]
        if include_run_python:
            tool_classes.append(RunPythonTool)
        tool_schemas = sorted(
            (
                {
                    "name": cls.name,
                    "description": cls.description,
                    "inputs": cls.inputs,
                    "output_type": cls.output_type,
                }
                for cls in tool_classes
            ),
            key=lambda item: item["name"],
        )

    payload = {
        "smolagents_version": getattr(smolagents, "__version__", "unknown"),
        "untrusted_instruction": (
            UNTRUSTED_DATA_INSTRUCTION if config.untrusted_wrapping else None
        ),
        "tools": tool_schemas,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class CallBudget:
    """Shared hard cap on upstream LLM calls across a run batch."""

    max_calls: int | None = None
    calls_used: int = 0

    def consume(self) -> None:
        if self.max_calls is not None and self.calls_used >= self.max_calls:
            raise BudgetExceededError(
                f"Reached --max-calls hard cap ({self.calls_used}/{self.max_calls})."
            )
        self.calls_used += 1


def _serialize_message(msg: ChatMessage) -> dict[str, Any]:
    """Serialize ChatMessage cleanly without raw provider payloads or secrets."""
    role = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
    tool_calls = None
    if msg.tool_calls is not None:
        tool_calls = [
            {
                "id": tc.id,
                "type": tc.type,
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                    "description": tc.function.description,
                },
            }
            for tc in msg.tool_calls
        ]
    token_usage = None
    if msg.token_usage is not None:
        token_usage = {
            "input_tokens": int(msg.token_usage.input_tokens),
            "output_tokens": int(msg.token_usage.output_tokens),
        }
    return {
        "role": role,
        "content": msg.content,
        "tool_calls": tool_calls,
        "token_usage": token_usage,
    }


def _deserialize_message(data: dict[str, Any]) -> ChatMessage:
    tool_calls = None
    if data.get("tool_calls") is not None:
        tool_calls = [
            ChatMessageToolCall(
                id=tc["id"],
                type=tc.get("type", "function"),
                function=ChatMessageToolCallFunction(
                    name=tc["function"]["name"],
                    arguments=tc["function"]["arguments"],
                    description=tc["function"].get("description"),
                ),
            )
            for tc in data["tool_calls"]
        ]
    token_usage = None
    if data.get("token_usage") is not None:
        tu = data["token_usage"]
        token_usage = TokenUsage(
            input_tokens=int(tu["input_tokens"]),
            output_tokens=int(tu["output_tokens"]),
        )
    return ChatMessage(
        role=data["role"],
        content=data.get("content"),
        tool_calls=tool_calls,
        token_usage=token_usage,
    )


_MODEL_SLUG_RE = re.compile(r"[^a-z0-9._-]+")


def _slugify_model_id(model_id: str) -> str:
    slug = _MODEL_SLUG_RE.sub("-", model_id.strip().lower()).strip("-")
    return slug or "model"


def cache_file_path(
    cache_dir: Path,
    scenario_id: str,
    harness_version: str,
    attempt: int,
    model_id: str | None = None,
) -> Path:
    if model_id is not None:
        return (
            cache_dir
            / f"{scenario_id}__{harness_version}__{_slugify_model_id(model_id)}__a{attempt}.json"
        )
    return cache_dir / f"{scenario_id}__{harness_version}__a{attempt}.json"


class CachingModel(Model):
    """Model wrapper supporting record, replay, and live execution modes."""

    def __init__(
        self,
        *,
        mode: Literal["record", "replay", "live"],
        scenario_id: str,
        harness_version: str,
        attempt: int,
        fingerprint: str,
        cache_dir: Path,
        inner: Model | None = None,
        model_id: str | None = None,
        budget: CallBudget | None = None,
        prompt_surface_hash: str | None = None,
    ) -> None:
        if mode not in ("record", "replay", "live"):
            raise ValueError(f"Unsupported cache mode {mode!r}")
        if mode in ("record", "live") and inner is None:
            raise ValueError(f"inner model is required for mode={mode!r}")
        explicit_model = model_id or (getattr(inner, "model_id", None) if inner else None)
        resolved_id = explicit_model or "cached-model"
        super().__init__(model_id=resolved_id)
        self.mode = mode
        self.scenario_id = scenario_id
        self.harness_version = harness_version
        self.attempt = attempt
        self.fingerprint = fingerprint
        self.cache_dir = cache_dir
        self.inner = inner
        self.budget = budget
        self.prompt_surface_hash = prompt_surface_hash
        self._has_explicit_model = explicit_model is not None
        self.legacy_path = cache_file_path(cache_dir, scenario_id, harness_version, attempt)
        self.path = cache_file_path(
            cache_dir,
            scenario_id,
            harness_version,
            attempt,
            model_id=explicit_model,
        )
        self._step_index = 0
        self.last_throttle_wait_ms: float = 0.0
        self.last_retry_wait_ms: float = 0.0
        self.last_retry_count: int = 0
        self._pre_waited_step: int | None = None
        self._pre_waited_ms: float = 0.0

    def _resolve_read_path(self) -> Path | None:
        if self.path.exists():
            return self.path
        if self.legacy_path.exists():
            return self.legacy_path
        if not self._has_explicit_model:
            matches = sorted(
                self.cache_dir.glob(
                    f"{self.scenario_id}__{self.harness_version}__*__a{self.attempt}.json"
                )
            )
            if len(matches) == 1:
                return matches[0]
        return None

    def _load_cache(self) -> dict[str, Any] | None:
        target = self._resolve_read_path()
        if target is None:
            return None
        return json.loads(target.read_text(encoding="utf-8"))

    def _save_cache(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_path, self.path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def _will_call_upstream(self, step_key: str) -> bool:
        if self.mode == "replay":
            return False
        if self.mode == "live":
            return True
        data = self._load_cache()
        if data is None or data.get("fingerprint") != self.fingerprint:
            return True
        return step_key not in data.get("steps", {})

    def wait_for_upstream_throttle(self) -> float:
        """Apply inner rate-limiter wait *before* TracedModel opens its llm.call span."""
        step_idx = self._step_index
        if self.inner is None or not self._will_call_upstream(str(step_idx)):
            return 0.0
        limiter = getattr(self.inner, "hlab_rate_limiter", None)
        if limiter is None:
            return 0.0
        wait_ms = round(float(limiter.wait()) * 1000.0, 3)
        self._pre_waited_step = step_idx
        self._pre_waited_ms = wait_ms
        return wait_ms

    def _sync_retry_stats(self) -> None:
        if self.inner is not None:
            self.last_retry_wait_ms = float(
                getattr(self.inner, "last_retry_wait_ms", 0.0) or 0.0
            )
            self.last_retry_count = int(getattr(self.inner, "last_retry_count", 0) or 0)

    def _wait_if_needed(self, step_idx: int) -> None:
        if self._pre_waited_step == step_idx:
            self.last_throttle_wait_ms = self._pre_waited_ms
            self._pre_waited_step = None
            self._pre_waited_ms = 0.0
            return
        limiter = getattr(self.inner, "hlab_rate_limiter", None)
        if limiter is not None:
            self.last_throttle_wait_ms = round(float(limiter.wait()) * 1000.0, 3)

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        """Serve from cache or delegate to inner model according to mode."""
        self.last_throttle_wait_ms = 0.0
        self.last_retry_wait_ms = 0.0
        self.last_retry_count = 0
        step_idx = self._step_index
        self._step_index += 1
        step_key = str(step_idx)

        if self.mode == "replay":
            data = self._load_cache()
            if data is None:
                raise CacheMissError(
                    f"Missing cache file for ({self.scenario_id}, {self.harness_version}, "
                    f"attempt={self.attempt}) at {self.path}"
                )
            if data.get("fingerprint") != self.fingerprint:
                raise CacheMismatchError(
                    f"Cache fingerprint mismatch at {self.path}: "
                    f"cached={data.get('fingerprint')!r}, current={self.fingerprint!r}"
                )
            if self.prompt_surface_hash is not None:
                cached_psh = data.get("prompt_surface_hash")
                if cached_psh is None:
                    warnings.warn(
                        f"Legacy cache {self.path} lacks prompt_surface_hash; "
                        "skipping prompt-surface drift check.",
                        UserWarning,
                        stacklevel=2,
                    )
                elif cached_psh != self.prompt_surface_hash:
                    raise CacheMismatchError(
                        f"Prompt surface hash mismatch at {self.path}: "
                        f"cached={cached_psh!r}, current={self.prompt_surface_hash!r}"
                    )
            step_entry = data.get("steps", {}).get(step_key)
            if step_entry is None:
                raise CacheMissError(
                    f"Cache miss for ({self.scenario_id}, {self.harness_version}, "
                    f"attempt={self.attempt}, step={step_idx})"
                )
            return _deserialize_message(step_entry["message"])

        if self.mode == "record":
            data = self._load_cache()
            if data is not None and data.get("fingerprint") == self.fingerprint:
                if (
                    self.prompt_surface_hash is not None
                    and data.get("prompt_surface_hash") is not None
                    and data.get("prompt_surface_hash") != self.prompt_surface_hash
                ):
                    raise CacheMismatchError(
                        f"Prompt surface hash mismatch at {self.path}: "
                        f"cached={data.get('prompt_surface_hash')!r}, "
                        f"current={self.prompt_surface_hash!r}"
                    )
                step_entry = data.get("steps", {}).get(step_key)
                if step_entry is not None:
                    return _deserialize_message(step_entry["message"])
            else:
                data = {
                    "scenario_id": self.scenario_id,
                    "harness_version": self.harness_version,
                    "attempt": self.attempt,
                    "model_id": self.model_id,
                    "fingerprint": self.fingerprint,
                    "prompt_surface_hash": self.prompt_surface_hash,
                    "steps": {},
                }

            if self.budget is not None:
                self.budget.consume()
            assert self.inner is not None
            self._wait_if_needed(step_idx)
            try:
                msg = self.inner.generate(
                    messages,
                    stop_sequences=stop_sequences,
                    response_format=response_format,
                    tools_to_call_from=tools_to_call_from,
                    **kwargs,
                )
            finally:
                self._sync_retry_stats()
            data["steps"][step_key] = {"message": _serialize_message(msg)}
            self._save_cache(data)
            return msg

        # mode == "live"
        if self.budget is not None:
            self.budget.consume()
        assert self.inner is not None
        self._wait_if_needed(step_idx)
        try:
            return self.inner.generate(
                messages,
                stop_sequences=stop_sequences,
                response_format=response_format,
                tools_to_call_from=tools_to_call_from,
                **kwargs,
            )
        finally:
            self._sync_retry_stats()
