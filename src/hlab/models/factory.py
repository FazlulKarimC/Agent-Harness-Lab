"""Factory for live OpenAIServerModel configured from environment variables."""

from __future__ import annotations

import os
from typing import Any

from smolagents import OpenAIServerModel

DEFAULT_RPM: float = 5.0
DEFAULT_TIMEOUT_S: float = 90.0
DEFAULT_MAX_RETRIES: int = 5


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
    """Construct an OpenAIServerModel with M0-verified throttling and 503 retries."""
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

    kwargs: dict[str, Any] = {
        "model_id": resolved_model_id,
        "api_key": resolved_key,
        "temperature": 0,
        "requests_per_minute": rpm,
        "client_kwargs": {
            "timeout": DEFAULT_TIMEOUT_S,
            "max_retries": DEFAULT_MAX_RETRIES,
        },
    }
    if resolved_base is not None:
        kwargs["api_base"] = resolved_base
    return OpenAIServerModel(**kwargs)
