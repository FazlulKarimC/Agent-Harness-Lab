"""Unit tests for pluggable ToolRegistry and dynamic build_gateway_tool."""

from __future__ import annotations

import json

from hlab.env.db import create_db
from hlab.env.session import Session
from hlab.env.tools import build_gateway_tool
from hlab.harness.config import V2
from hlab.harness.errors import TransientToolError
from hlab.harness.gateway import ToolGateway
from hlab.harness.registry import DEFAULT_TOOL_REGISTRY, ToolMetadata
from hlab.harness.wrapping import wrap_tool_output


def test_registry_fail_safe_defaults_for_unknown_tools() -> None:
    meta = DEFAULT_TOOL_REGISTRY.get("unregistered_external_tool")
    assert meta.mutating is True
    assert meta.retryable is False
    assert meta.wrap_entire_output is True
    assert DEFAULT_TOOL_REGISTRY.is_mutating("issue_refund") is True
    assert DEFAULT_TOOL_REGISTRY.is_mutating("get_order_status") is False
    assert DEFAULT_TOOL_REGISTRY.is_retryable("get_order_status") is True
    assert DEFAULT_TOOL_REGISTRY.is_retryable("issue_refund") is False

    wrapped = wrap_tool_output("unregistered_external_tool", '{"x": 1}')
    assert wrapped.startswith('<untrusted_data source="tool:unregistered_external_tool">')


def test_build_gateway_tool_validates_and_never_retries_mutating_custom_tool() -> None:
    db = create_db()
    reg = DEFAULT_TOOL_REGISTRY.copy()
    reg.register(
        ToolMetadata(
            name="custom_lookup",
            mutating=True,
            retryable=False,
            wrap_entire_output=True,
            source_prefix="mcp",
        )
    )
    attempts = {"n": 0}

    def _impl(query: str, limit: int | None = None) -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TransientToolError("503")
        return json.dumps({"query": query, "limit": limit})

    try:
        from dataclasses import replace

        cfg = replace(
            V2,
            retryable_tools=V2.retryable_tools | {"custom_lookup"},
            role_allowlist={
                r: ts | {"custom_lookup"} for r, ts in V2.role_allowlist.items()
            },
        )
        gw = ToolGateway(db=db, session=Session(), config=cfg, registry=reg)
        tool = build_gateway_tool(
            name="custom_lookup",
            description="Custom MCP lookup tool",
            inputs={
                "query": {"type": "string", "description": "Search query"},
                "limit": {"type": "integer", "description": "Max items", "nullable": True},
            },
            gateway=gw,
            impl=_impl,
        )
        assert tool.name == "custom_lookup"
        # Mutating custom tool must NOT be auto-retried despite being in retryable_tools
        try:
            tool.forward(query="refund")
        except TransientToolError:
            pass
        assert attempts["n"] == 1

        # Second call succeeds and wraps output in <untrusted_data source="mcp:custom_lookup">
        out = tool.forward(query="refund")
        assert '<untrusted_data source="mcp:custom_lookup">' in out
    finally:
        db.close()
