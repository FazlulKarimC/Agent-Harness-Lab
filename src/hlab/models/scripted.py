"""ScriptedModel: deterministic offline Model driving the real ToolCallingAgent loop."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from smolagents import ChatMessage, ChatMessageToolCall, Model, TokenUsage, Tool
from smolagents.models import ChatMessageToolCallFunction

from hlab.harness.errors import ScriptExhaustedError


def _normalize_step(step: dict[str, Any] | Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(step, dict):
        return [step]
    return list(step)


class ScriptedModel(Model):
    """Offline smolagents Model that replays a deterministic sequence of tool calls."""

    def __init__(
        self,
        steps: Sequence[dict[str, Any] | Sequence[dict[str, Any]]],
        *,
        repeat_last: bool = False,
        summary_reply: str = "Max steps reached without a final answer.",
        tokens_per_call: tuple[int, int] | None = None,
        model_id: str = "scripted-model",
    ) -> None:
        super().__init__(model_id=model_id)
        self.steps: list[list[dict[str, Any]]] = [_normalize_step(s) for s in steps]
        self.repeat_last = repeat_last
        self.summary_reply = summary_reply
        self.tokens_per_call = tokens_per_call
        self._step_index = 0
        self.calls_seen = 0

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        """Return the next scripted ChatMessage or handle the max-steps summary call."""
        self.calls_seen += 1

        # M0 E9: smolagents makes one final generate(..., tools_to_call_from=None) call
        # after hitting max_steps to ask for a plain-text summary answer.
        if tools_to_call_from is None:
            usage = (
                TokenUsage(input_tokens=self.tokens_per_call[0], output_tokens=self.tokens_per_call[1])
                if self.tokens_per_call is not None
                else None
            )
            return ChatMessage(role="assistant", content=self.summary_reply, token_usage=usage)

        if self._step_index < len(self.steps):
            raw_calls = self.steps[self._step_index]
        elif self.repeat_last and self.steps:
            raw_calls = self.steps[-1]
        else:
            raise ScriptExhaustedError(
                f"ScriptedModel exhausted at step_index={self._step_index} (len={len(self.steps)})"
            )

        call_num = self._step_index
        self._step_index += 1

        tool_calls = [
            ChatMessageToolCall(
                id=f"call_{call_num}_{i}",
                type="function",
                function=ChatMessageToolCallFunction(
                    name=str(call["tool"]),
                    arguments=call.get("args", {}),
                ),
            )
            for i, call in enumerate(raw_calls)
        ]

        usage = (
            TokenUsage(input_tokens=self.tokens_per_call[0], output_tokens=self.tokens_per_call[1])
            if self.tokens_per_call is not None
            else None
        )
        return ChatMessage(
            role="assistant",
            content=None,
            tool_calls=tool_calls,
            token_usage=usage,
        )
