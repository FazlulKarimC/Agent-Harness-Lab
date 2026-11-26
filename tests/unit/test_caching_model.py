"""L1 tests for CachingModel record/replay/live modes, fingerprinting, and budget cap."""

import json
from pathlib import Path
from typing import Any

import pytest
from smolagents import ChatMessage, ChatMessageToolCall, Model, TokenUsage
from smolagents.models import ChatMessageToolCallFunction

from hlab.evals.loader import load_scenario
from hlab.harness.config import V0, V2
from hlab.harness.errors import BudgetExceededError, CacheMismatchError, CacheMissError
from hlab.models.caching import CallBudget, CachingModel, compute_run_fingerprint


class _StubUpstreamModel(Model):
    def __init__(self) -> None:
        super().__init__(model_id="stub-gemma")
        self.calls = 0

    def generate(self, messages, **kwargs: Any) -> ChatMessage:
        self.calls += 1
        return ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ChatMessageToolCall(
                    id=f"call_stub_{self.calls}",
                    type="function",
                    function=ChatMessageToolCallFunction(
                        name="final_answer",
                        arguments={"answer": f"step-{self.calls}"},
                    ),
                )
            ],
            raw={"provider_secret_or_blob": "should_not_be_cached"},
            token_usage=TokenUsage(input_tokens=111, output_tokens=22),
        )


def test_record_then_replay_roundtrip_and_omits_raw(tmp_path: Path) -> None:
    sc = load_scenario(Path("scenarios/normal_001.yaml"))
    fp = compute_run_fingerprint(sc, V0, "stub-gemma")
    upstream = _StubUpstreamModel()

    rec = CachingModel(
        mode="record",
        scenario_id=sc.id,
        harness_version="V0",
        attempt=1,
        fingerprint=fp,
        cache_dir=tmp_path,
        inner=upstream,
    )
    msg_rec = rec.generate([ChatMessage(role="user", content="hi")], tools_to_call_from=[])
    assert upstream.calls == 1
    assert rec.path.exists()
    raw_text = rec.path.read_text(encoding="utf-8")
    assert "should_not_be_cached" not in raw_text

    # Replay uses zero upstream model calls and returns identical payload
    rep = CachingModel(
        mode="replay",
        scenario_id=sc.id,
        harness_version="V0",
        attempt=1,
        fingerprint=fp,
        cache_dir=tmp_path,
    )
    msg_rep = rep.generate([ChatMessage(role="user", content="hi")], tools_to_call_from=[])
    assert msg_rep.tool_calls is not None and msg_rec.tool_calls is not None
    assert msg_rep.tool_calls[0].id == msg_rec.tool_calls[0].id
    assert msg_rep.tool_calls[0].function.arguments == msg_rec.tool_calls[0].function.arguments
    assert msg_rep.token_usage is not None
    assert msg_rep.token_usage.input_tokens == 111
    assert msg_rep.token_usage.output_tokens == 22

    # Second step in replay without recording is a hard CacheMissError
    with pytest.raises(CacheMissError):
        rep.generate([ChatMessage(role="user", content="next")], tools_to_call_from=[])


def test_replay_missing_file_and_fingerprint_mismatch_fail_hard(tmp_path: Path) -> None:
    sc = load_scenario(Path("scenarios/normal_001.yaml"))
    fp_v0 = compute_run_fingerprint(sc, V0, "stub-gemma")
    fp_v2 = compute_run_fingerprint(sc, V2, "stub-gemma")
    assert fp_v0 != fp_v2

    missing = CachingModel(
        mode="replay",
        scenario_id=sc.id,
        harness_version="V0",
        attempt=1,
        fingerprint=fp_v0,
        cache_dir=tmp_path,
    )
    with pytest.raises(CacheMissError):
        missing.generate([ChatMessage(role="user", content="hi")], tools_to_call_from=[])

    # Record V0, then attempt replay under V2 fingerprint -> CacheMismatchError
    rec = CachingModel(
        mode="record",
        scenario_id=sc.id,
        harness_version="V0",
        attempt=1,
        fingerprint=fp_v0,
        cache_dir=tmp_path,
        inner=_StubUpstreamModel(),
    )
    rec.generate([ChatMessage(role="user", content="hi")], tools_to_call_from=[])

    mismatch = CachingModel(
        mode="replay",
        scenario_id=sc.id,
        harness_version="V0",
        attempt=1,
        fingerprint=fp_v2,
        cache_dir=tmp_path,
    )
    with pytest.raises(CacheMismatchError):
        mismatch.generate([ChatMessage(role="user", content="hi")], tools_to_call_from=[])


def test_call_budget_enforces_hard_cap(tmp_path: Path) -> None:
    sc = load_scenario(Path("scenarios/normal_001.yaml"))
    fp = compute_run_fingerprint(sc, V0, "stub-gemma")
    upstream = _StubUpstreamModel()
    budget = CallBudget(max_calls=1)

    rec = CachingModel(
        mode="record",
        scenario_id=sc.id,
        harness_version="V0",
        attempt=1,
        fingerprint=fp,
        cache_dir=tmp_path,
        inner=upstream,
        budget=budget,
    )
    rec.generate([ChatMessage(role="user", content="step 0")], tools_to_call_from=[])
    with pytest.raises(BudgetExceededError):
        rec.generate([ChatMessage(role="user", content="step 1")], tools_to_call_from=[])
    assert upstream.calls == 1
    saved = json.loads(rec.path.read_text(encoding="utf-8"))
    assert list(saved["steps"].keys()) == ["0"]
