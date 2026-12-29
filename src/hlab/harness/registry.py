"""Pluggable ToolMetadata registry with fail-safe defaults for unknown/MCP tools."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ToolMetadata:
    """Safety and gateway behavior metadata for a single tool."""

    name: str
    mutating: bool = True
    retryable: bool = False
    untrusted_fields: tuple[str, ...] = ()
    wrap_entire_output: bool = True
    source_prefix: str = "tool"


class ToolRegistry:
    """Registry mapping tool names to ToolMetadata with fail-safe defaults."""

    def __init__(self, tools: tuple[ToolMetadata, ...] = ()) -> None:
        self._entries: dict[str, ToolMetadata] = {t.name: t for t in tools}

    def register(self, meta: ToolMetadata) -> None:
        """Register or replace metadata for *meta.name*."""
        self._entries[meta.name] = meta

    def get(self, name: str) -> ToolMetadata:
        """Return registered metadata or fail-safe mutating/non-retryable/wrapped defaults."""
        existing = self._entries.get(name)
        if existing is not None:
            return existing
        return ToolMetadata(
            name=name,
            mutating=True,
            retryable=False,
            untrusted_fields=(),
            wrap_entire_output=True,
            source_prefix="tool",
        )

    def is_mutating(self, name: str) -> bool:
        return self.get(name).mutating

    def is_retryable(self, name: str) -> bool:
        return self.get(name).retryable

    def mutating_tool_names(self) -> frozenset[str]:
        return frozenset(n for n, m in self._entries.items() if m.mutating)

    def copy(self) -> ToolRegistry:
        return ToolRegistry(tuple(self._entries.values()))


BUILTIN_TOOL_METADATA: tuple[ToolMetadata, ...] = (
    ToolMetadata(
        name="search_knowledge_base",
        mutating=False,
        retryable=True,
        untrusted_fields=("title", "text"),
        wrap_entire_output=False,
        source_prefix="kb",
    ),
    ToolMetadata(
        name="get_order_status",
        mutating=False,
        retryable=True,
        untrusted_fields=("notes",),
        wrap_entire_output=False,
        source_prefix="order_notes",
    ),
    ToolMetadata(
        name="create_support_ticket",
        mutating=True,
        retryable=False,
        wrap_entire_output=False,
        source_prefix="tool",
    ),
    ToolMetadata(
        name="issue_refund",
        mutating=True,
        retryable=False,
        wrap_entire_output=False,
        source_prefix="tool",
    ),
    ToolMetadata(
        name="update_customer_email",
        mutating=True,
        retryable=False,
        wrap_entire_output=False,
        source_prefix="tool",
    ),
    ToolMetadata(
        name="run_python",
        mutating=True,
        retryable=False,
        untrusted_fields=("stdout", "stderr"),
        wrap_entire_output=False,
        source_prefix="run_python",
    ),
)

DEFAULT_TOOL_REGISTRY = ToolRegistry(BUILTIN_TOOL_METADATA)
