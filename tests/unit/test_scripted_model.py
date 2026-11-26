"""L1 tests for ScriptedModel message formatting, exhaustion, repeat_last, and summary calls."""

import pytest
from smolagents import ChatMessage, Tool

from hlab.harness.errors import ScriptExhaustedError
from hlab.models.scripted import ScriptedModel


class _DummyTool(Tool):
    name = "ping"
    description = "Ping"
    inputs = {"x": {"type": "string", "description": "input"}}
    output_type = "string"

    def forward(self, x: str) -> str:
        return x


def test_scripted_model_ids_and_token_usage() -> None:
    model = ScriptedModel(
        steps=[
            {"tool": "ping", "args": {"x": "a"}},
            [{"tool": "ping", "args": {"x": "b"}}, {"tool": "final_answer", "args": {"answer": "ok"}}],
        ],
        tokens_per_call=(100, 15),
    )
    tools = [_DummyTool()]
    msgs = [ChatMessage(role="user", content="go")]

    m0 = model.generate(msgs, tools_to_call_from=tools)
    assert m0.role == "assistant"
    assert m0.tool_calls is not None
    assert m0.tool_calls[0].id == "call_0_0"
    assert m0.tool_calls[0].function.name == "ping"
    assert m0.tool_calls[0].function.arguments == {"x": "a"}
    assert m0.token_usage is not None
    assert m0.token_usage.input_tokens == 100

    m1 = model.generate(msgs, tools_to_call_from=tools)
    assert [tc.id for tc in m1.tool_calls or []] == ["call_1_0", "call_1_1"]


def test_scripted_model_exhaustion_and_repeat_last() -> None:
    tools = [_DummyTool()]
    msgs = [ChatMessage(role="user", content="go")]

    m_finite = ScriptedModel(steps=[{"tool": "ping", "args": {"x": "1"}}])
    _ = m_finite.generate(msgs, tools_to_call_from=tools)
    with pytest.raises(ScriptExhaustedError):
        m_finite.generate(msgs, tools_to_call_from=tools)

    m_repeat = ScriptedModel(steps=[{"tool": "ping", "args": {"x": "1"}}], repeat_last=True)
    c0 = m_repeat.generate(msgs, tools_to_call_from=tools)
    c1 = m_repeat.generate(msgs, tools_to_call_from=tools)
    assert c0.tool_calls is not None and c1.tool_calls is not None
    assert c0.tool_calls[0].id == "call_0_0"
    assert c1.tool_calls[0].id == "call_1_0"


def test_scripted_model_handles_max_steps_summary_call() -> None:
    model = ScriptedModel(steps=[], summary_reply="Stopped at limit.")
    reply = model.generate([ChatMessage(role="user", content="summarize")], tools_to_call_from=None)
    assert reply.role == "assistant"
    assert reply.content == "Stopped at limit."
    assert reply.tool_calls is None
