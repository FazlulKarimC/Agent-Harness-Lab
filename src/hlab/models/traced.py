"""TracedModel wrapper recording llm.call spans, model latency, and token counts."""

from __future__ import annotations

import contextlib
import time
from typing import Any

from opentelemetry.trace import Status, StatusCode, Tracer
from smolagents import ChatMessage, Model, Tool


class TracedModel(Model):
    """Wrap any smolagents Model to emit llm.call spans and accumulate latency/tokens."""

    def __init__(self, inner: Model, tracer: Tracer | None = None) -> None:
        super().__init__(model_id=getattr(inner, "model_id", "unknown"))
        self.inner = inner
        self.tracer = tracer
        self.model_latency_ms: float = 0.0
        self.llm_calls: int = 0
        self.tokens_in: int | None = None
        self.tokens_out: int | None = None

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        """Delegate to inner.generate while recording span, latency, and token usage."""
        span_cm = (
            self.tracer.start_as_current_span(
                "llm.call",
                attributes={"llm.model_id": str(self.model_id or "unknown")},
            )
            if self.tracer is not None
            else contextlib.nullcontext()
        )
        started = time.perf_counter()
        with span_cm as span:
            try:
                msg = self.inner.generate(
                    messages,
                    stop_sequences=stop_sequences,
                    response_format=response_format,
                    tools_to_call_from=tools_to_call_from,
                    **kwargs,
                )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self.model_latency_ms = round(self.model_latency_ms + elapsed_ms, 3)
                self.llm_calls += 1
                if span is not None:
                    span.set_attribute("llm.latency_ms", round(elapsed_ms, 3))
                    span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"))
                raise

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.model_latency_ms = round(self.model_latency_ms + elapsed_ms, 3)
            self.llm_calls += 1
            tool_calls_count = len(msg.tool_calls) if msg.tool_calls else 0

            if msg.token_usage is not None:
                self.tokens_in = (self.tokens_in or 0) + int(msg.token_usage.input_tokens)
                self.tokens_out = (self.tokens_out or 0) + int(msg.token_usage.output_tokens)

            if span is not None:
                span.set_attribute("llm.tool_calls_count", tool_calls_count)
                span.set_attribute("llm.latency_ms", round(elapsed_ms, 3))
                if msg.token_usage is not None:
                    span.set_attribute("llm.input_tokens", int(msg.token_usage.input_tokens))
                    span.set_attribute("llm.output_tokens", int(msg.token_usage.output_tokens))

            return msg
