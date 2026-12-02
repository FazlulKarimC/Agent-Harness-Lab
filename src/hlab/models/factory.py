"""Factory for live OpenAIServerModel configured from environment variables."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from typing import Any

from smolagents import OpenAIServerModel

DEFAULT_RPM: float = 5.0
DEFAULT_TIMEOUT_S: float = 90.0
DEFAULT_MAX_RETRIES: int = 5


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
) -> OpenAIServerModel:
    """Construct an OpenAIServerModel with external RPM limiter and 503 retries."""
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

    # Keep smolagents' internal rate limiter disabled so waits stay outside timed generate().
    kwargs: dict[str, Any] = {
        "model_id": resolved_model_id,
        "api_key": resolved_key,
        "temperature": 0,
        "requests_per_minute": None,
        "client_kwargs": {
            "timeout": DEFAULT_TIMEOUT_S,
            "max_retries": DEFAULT_MAX_RETRIES,
        },
    }
    if resolved_base is not None:
        kwargs["api_base"] = resolved_base
    model = OpenAIServerModel(**kwargs)
    model.hlab_rpm = rpm  # type: ignore[attr-defined]
    model.hlab_rate_limiter = RateLimiter(rpm)  # type: ignore[attr-defined]
    return model
