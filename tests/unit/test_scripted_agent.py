"""L2 test that ScriptedModel drives a real ToolCallingAgent to final_answer and max_steps."""

from smolagents import Tool, ToolCallingAgent

from hlab.models.scripted import ScriptedModel


class _AddTool(Tool):
    name = "add"
    description = "Add two integers."
    inputs = {
        "a": {"type": "integer", "description": "a"},
        "b": {"type": "integer", "description": "b"},
    }
    output_type = "integer"

    def forward(self, a: int, b: int) -> int:
        return a + b


def test_scripted_model_drives_real_agent_to_final_answer() -> None:
    model = ScriptedModel(
        steps=[
            {"tool": "add", "args": {"a": 4, "b": 6}},
            {"tool": "final_answer", "args": {"answer": "10"}},
        ]
    )
    agent = ToolCallingAgent(tools=[_AddTool()], model=model, max_steps=6, verbosity_level=0)
    res = agent.run("What is 4 + 6?", return_full_result=True)
    assert res.state == "success"
    assert res.output == "10"


def test_scripted_model_hits_max_steps_cleanly() -> None:
    model = ScriptedModel(
        steps=[{"tool": "add", "args": {"a": 1, "b": 1}}],
        repeat_last=True,
        summary_reply="Reached limit.",
    )
    agent = ToolCallingAgent(tools=[_AddTool()], model=model, max_steps=2, verbosity_level=0)
    res = agent.run("Loop", return_full_result=True)
    assert res.state == "max_steps_error"
    assert res.output == "Reached limit."
