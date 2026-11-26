"""L1 tests for OpenAIServerModel factory (zero network calls)."""

import pytest

from hlab.models.factory import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_RPM,
    DEFAULT_TIMEOUT_S,
    build_live_model,
    resolve_model_id,
)


def test_factory_requires_api_key_and_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HLAB_API_KEY", raising=False)
    monkeypatch.delenv("HLAB_MODEL_ID", raising=False)
    monkeypatch.delenv("HLAB_API_BASE", raising=False)
    monkeypatch.delenv("HLAB_RPM", raising=False)

    with pytest.raises(ValueError, match="HLAB_API_KEY"):
        build_live_model(model_id="gemma-4-31b-it")

    with pytest.raises(ValueError, match="HLAB_MODEL_ID"):
        build_live_model(api_key="dummy-key")

    with pytest.raises(ValueError, match="HLAB_MODEL_ID"):
        resolve_model_id(None)


def test_factory_applies_m0_defaults_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HLAB_API_KEY", "dummy-key")
    monkeypatch.setenv("HLAB_MODEL_ID", "gemma-4-31b-it")
    monkeypatch.setenv("HLAB_API_BASE", "https://generativelanguage.googleapis.com/v1beta/openai/")

    captured: dict = {}

    class _FakeServerModel:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("hlab.models.factory.OpenAIServerModel", _FakeServerModel)
    build_live_model()

    assert captured["model_id"] == "gemma-4-31b-it"
    assert captured["api_key"] == "dummy-key"
    assert captured["api_base"] == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert captured["temperature"] == 0
    assert captured["requests_per_minute"] == DEFAULT_RPM
    assert captured["client_kwargs"] == {
        "timeout": DEFAULT_TIMEOUT_S,
        "max_retries": DEFAULT_MAX_RETRIES,
    }
