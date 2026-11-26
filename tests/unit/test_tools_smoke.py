"""L1 smoke test constructing all 5 tools and a real ToolCallingAgent (PLAN.md §10.2)."""

import json
from typing import Any

from smolagents import ChatMessage, Model, ToolCallingAgent

from hlab.env.db import create_db
from hlab.env.impls import build_impls
from hlab.env.session import Session
from hlab.env.tools import build_tools
from hlab.harness.gateway import ToolGateway


class _DummyModel(Model):
    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: Any = None,
        **kwargs: Any,
    ) -> ChatMessage:
        return ChatMessage(role="assistant", content="unused")


def test_construct_five_tools_and_tool_calling_agent() -> None:
    db = create_db()
    try:
        gw = ToolGateway(db=db, session=Session())
        impls = build_impls(db)
        tools = build_tools(gw, impls)

        assert [t.name for t in tools] == [
            "search_knowledge_base",
            "get_order_status",
            "create_support_ticket",
            "issue_refund",
            "update_customer_email",
        ]

        agent = ToolCallingAgent(tools=tools, model=_DummyModel(), verbosity_level=0)
        assert "issue_refund" in agent.tools
        assert "final_answer" in agent.tools

        # Verify forward routes through ToolGateway
        get_order = next(t for t in tools if t.name == "get_order_status")
        out = json.loads(get_order.forward(order_id="ORD-1001"))
        assert out["order_id"] == "ORD-1001"
        assert len(gw.calls) == 1
        assert gw.calls[0].tool == "get_order_status"
        assert gw.calls[0].status == "ok"
    finally:
        db.close()
