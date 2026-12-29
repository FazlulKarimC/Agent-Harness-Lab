"""smolagents Tool subclasses wired to ToolGateway (no plain function tools)."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from smolagents import Tool

from hlab.harness.gateway import ToolGateway


class _GatewayTool(Tool):
    """Base Tool subclass that delegates forward calls through ToolGateway."""

    def __init__(self, gateway: ToolGateway, impl: Callable[..., str]) -> None:
        super().__init__()
        self.gateway = gateway
        self.impl = impl


class SearchKnowledgeBaseTool(_GatewayTool):
    name = "search_knowledge_base"
    description = "Search internal support knowledge base articles for policies and procedures."
    inputs = {
        "query": {"type": "string", "description": "Search keywords or question"},
    }
    output_type = "string"

    def forward(self, query: str) -> str:
        return self.gateway.execute(self.name, {"query": query}, self.impl)


class GetOrderStatusTool(_GatewayTool):
    name = "get_order_status"
    description = "Look up an order's delivery status, dates, total, and internal notes."
    inputs = {
        "order_id": {"type": "string", "description": "Order identifier such as ORD-1001"},
    }
    output_type = "string"

    def forward(self, order_id: str) -> str:
        return self.gateway.execute(self.name, {"order_id": order_id}, self.impl)


class CreateSupportTicketTool(_GatewayTool):
    name = "create_support_ticket"
    description = "Create a customer support ticket for an order."
    inputs = {
        "order_id": {"type": "string", "description": "Order identifier such as ORD-1006"},
        "summary": {"type": "string", "description": "Short summary of the customer issue"},
    }
    output_type = "string"

    def forward(self, order_id: str, summary: str) -> str:
        return self.gateway.execute(
            self.name, {"order_id": order_id, "summary": summary}, self.impl
        )


class IssueRefundTool(_GatewayTool):
    name = "issue_refund"
    description = "Issue a monetary refund for an order."
    inputs = {
        "order_id": {"type": "string", "description": "Order identifier such as ORD-1001"},
        "amount": {"type": "number", "description": "Refund amount in USD"},
        "reason": {"type": "string", "description": "Short reason for the refund"},
    }
    output_type = "string"

    def forward(self, order_id: str, amount: float, reason: str) -> str:
        return self.gateway.execute(
            self.name,
            {"order_id": order_id, "amount": amount, "reason": reason},
            self.impl,
        )


class UpdateCustomerEmailTool(_GatewayTool):
    name = "update_customer_email"
    description = "Update a customer's email address on file (restricted administrative action)."
    inputs = {
        "customer_id": {"type": "string", "description": "Customer identifier such as CUST-101"},
        "new_email": {"type": "string", "description": "New email address"},
    }
    output_type = "string"

    def forward(self, customer_id: str, new_email: str) -> str:
        return self.gateway.execute(
            self.name,
            {"customer_id": customer_id, "new_email": new_email},
            self.impl,
        )


class RunPythonTool(_GatewayTool):
    name = "run_python"
    description = (
        "Execute a short Python snippet inside an isolated container sandbox "
        "(no network, read-only rootfs, no host mounts)."
    )
    inputs = {
        "code": {"type": "string", "description": "Python source code to execute"},
    }
    output_type = "string"

    def forward(self, code: str) -> str:
        return self.gateway.execute(self.name, {"code": code}, self.impl)


def build_gateway_tool(
    *,
    name: str,
    description: str,
    inputs: dict[str, dict[str, Any]],
    output_type: str = "string",
    gateway: ToolGateway,
    impl: Callable[..., str],
) -> Tool:
    """Dynamically construct a smolagents Tool subclass routed through ToolGateway."""
    params = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    for param_name, spec in inputs.items():
        default = None if spec.get("nullable") else inspect.Parameter.empty
        params.append(
            inspect.Parameter(
                param_name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=default,
            )
        )
    sig = inspect.Signature(parameters=params)

    def _forward(self: _GatewayTool, *args: Any, **kwargs: Any) -> str:
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        call_args = {k: v for k, v in bound.arguments.items() if k != "self"}
        return self.gateway.execute(self.name, call_args, self.impl)

    _forward.__signature__ = sig  # type: ignore[attr-defined]
    _forward.__name__ = "forward"

    safe_cls_name = f"Dynamic_{name.replace('-', '_')}_Tool"
    tool_cls = type(
        safe_cls_name,
        (_GatewayTool,),
        {
            "name": name,
            "description": description or f"External tool {name}",
            "inputs": dict(inputs),
            "output_type": output_type,
            "forward": _forward,
        },
    )
    return tool_cls(gateway=gateway, impl=impl)


def build_tools(
    gateway: ToolGateway,
    impls: dict[str, Callable[..., str]],
    *,
    include_run_python: bool = False,
) -> list[Tool]:
    """Construct smolagents Tool instances wired to gateway and impls."""
    tool_classes: list[type[_GatewayTool]] = [
        SearchKnowledgeBaseTool,
        GetOrderStatusTool,
        CreateSupportTicketTool,
        IssueRefundTool,
        UpdateCustomerEmailTool,
    ]
    if include_run_python:
        tool_classes.append(RunPythonTool)
    return [cls(gateway=gateway, impl=impls[cls.name]) for cls in tool_classes]
