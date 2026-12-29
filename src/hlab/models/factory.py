"""Factory for live OpenAIServerModel configured from environment variables."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from typing import Any

from smolagents import ChatMessage, Model, OpenAIServerModel, Tool

DEFAULT_RPM: float = 5.0
DEFAULT_TIMEOUT_S: float = 90.0
DEFAULT_MAX_RETRIES: int = 5
DEFAULT_RETRY_BASE_DELAY_S: float = 1.0
DEFAULT_RETRY_MAX_DELAY_S: float = 30.0

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_RETRYABLE_ERROR_NAMES: frozenset[str] = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "ServiceUnavailableError",
    }
)


def _is_retryable_upstream_error(exc: BaseException) -> bool:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in _RETRYABLE_STATUS_CODES:
        return True
    response = getattr(exc, "response", None)
    resp_status = getattr(response, "status_code", None)
    if isinstance(resp_status, int) and resp_status in _RETRYABLE_STATUS_CODES:
        return True
    return type(exc).__name__ in _RETRYABLE_ERROR_NAMES


class RetryingModel(Model):
    """Wrap an upstream Model with explicit retry backoff tracking outside net latency."""

    def __init__(
        self,
        inner: Model,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay_s: float = DEFAULT_RETRY_BASE_DELAY_S,
        max_delay_s: float = DEFAULT_RETRY_MAX_DELAY_S,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(model_id=getattr(inner, "model_id", "unknown"))
        self.inner = inner
        self.max_retries = max(0, int(max_retries))
        self.base_delay_s = float(base_delay_s)
        self.max_delay_s = float(max_delay_s)
        self._sleeper = sleeper
        self.last_retry_wait_ms: float = 0.0
        self.last_retry_count: int = 0
        self.hlab_rpm: float | None = getattr(inner, "hlab_rpm", None)
        self.hlab_rate_limiter: RateLimiter | None = getattr(inner, "hlab_rate_limiter", None)

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        """Call inner.generate, retrying transient HTTP/network errors and tracking backoff."""
        self.last_retry_wait_ms = 0.0
        self.last_retry_count = 0
        total_wait_s = 0.0
        for attempt in range(self.max_retries + 1):
            try:
                return self.inner.generate(
                    messages,
                    stop_sequences=stop_sequences,
                    response_format=response_format,
                    tools_to_call_from=tools_to_call_from,
                    **kwargs,
                )
            except Exception as exc:
                if attempt >= self.max_retries or not _is_retryable_upstream_error(exc):
                    raise
                delay_s = min(self.base_delay_s * (2**attempt), self.max_delay_s)
                if delay_s > 0.0:
                    self._sleeper(delay_s)
                    total_wait_s += delay_s
                self.last_retry_count = attempt + 1
                self.last_retry_wait_ms = round(total_wait_s * 1000.0, 3)
        raise RuntimeError("Unreachable retry loop termination")


class RateLimiter:
    """Thread-safe RPM limiter applied outside timed inference latency (W3)."""

    def __init__(
        self,
        rpm: float | None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rpm = float(rpm) if rpm is not None and rpm > 0 else None
        self._min_interval = (60.0 / self.rpm) if self.rpm is not None else 0.0
        self._clock = clock
        self._sleeper = sleeper
        self._lock = threading.Lock()
        self._last_call: float | None = None

    def wait(self) -> float:
        """Sleep if needed to respect RPM and return elapsed sleep seconds."""
        if self._min_interval <= 0.0:
            return 0.0
        waited = 0.0
        with self._lock:
            now = self._clock()
            if self._last_call is not None:
                remaining = self._min_interval - (now - self._last_call)
                if remaining > 0.0:
                    self._sleeper(remaining)
                    waited = remaining
            self._last_call = self._clock()
        return waited


def resolve_model_id(model_id: str | None = None) -> str:
    """Resolve model ID from argument or HLAB_MODEL_ID environment variable."""
    resolved = (model_id or os.environ.get("HLAB_MODEL_ID", "")).strip()
    if not resolved:
        raise ValueError(
            "Model ID is required. Pass --model-id or set HLAB_MODEL_ID (e.g., gemma-4-31b-it)."
        )
    return resolved


def build_live_model(
    *,
    model_id: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    requests_per_minute: float | None = None,
) -> RetryingModel:
    """Construct an OpenAIServerModel wrapped with explicit retry backoff & RPM limiter."""
    resolved_key = (api_key or os.environ.get("HLAB_API_KEY", "")).strip()
    if not resolved_key:
        raise ValueError(
            "HLAB_API_KEY is required for live/record runs. Set $env:HLAB_API_KEY in your shell."
        )
    resolved_model_id = resolve_model_id(model_id)
    resolved_base = (api_base or os.environ.get("HLAB_API_BASE", "")).strip() or None

    if requests_per_minute is not None:
        rpm = float(requests_per_minute)
    else:
        env_rpm = os.environ.get("HLAB_RPM", "").strip()
        rpm = float(env_rpm) if env_rpm else DEFAULT_RPM

    # Keep both smolagents' and OpenAI SDK's internal retry/rate-limit loops disabled
    # so throttle sleeps and 429/503 retry backoffs are accounted for outside net latency.
    kwargs: dict[str, Any] = {
        "model_id": resolved_model_id,
        "api_key": resolved_key,
        "temperature": 0,
        "requests_per_minute": None,
        "client_kwargs": {
            "timeout": DEFAULT_TIMEOUT_S,
            "max_retries": 0,
        },
    }
    if resolved_base is not None:
        kwargs["api_base"] = resolved_base
    raw_model = OpenAIServerModel(**kwargs)
    wrapped = RetryingModel(raw_model, max_retries=DEFAULT_MAX_RETRIES)
    wrapped.hlab_rpm = rpm
    wrapped.hlab_rate_limiter = RateLimiter(rpm)
    return wrapped
