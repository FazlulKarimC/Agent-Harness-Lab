"""Thin stdlib MCP JSON-RPC 2.0 stdio adapter (zero MCP SDK dependency)."""

from __future__ import annotations

import json
import os
import queue
import shlex
import subprocess
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, Protocol, runtime_checkable

from smolagents import Tool

from hlab.env.tools import build_gateway_tool
from hlab.harness.config import HarnessConfig
from hlab.harness.gateway import ToolGateway
from hlab.harness.registry import ToolMetadata, ToolRegistry

_JSON_SCHEMA_TYPE_MAP: dict[str, str] = {
    "string": "string",
    "integer": "integer",
    "number": "number",
    "boolean": "boolean",
    "array": "array",
    "object": "object",
}


@runtime_checkable
class McpTransport(Protocol):
    """Transport protocol for JSON-RPC 2.0 MCP exchanges (easy to mock offline)."""

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        ...

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        ...

    def close(self) -> None:
        ...


class McpProtocolError(RuntimeError):
    """Raised on MCP JSON-RPC errors, EOF, or timeouts."""


def _parse_command(command: str | list[str]) -> list[str]:
    if isinstance(command, list):
        return [str(part) for part in command]
    parts = shlex.split(command, posix=(os.name != "nt"))
    if os.name == "nt":
        return [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in ('"', "'") else p for p in parts]
    return parts


class StdioMcpTransport:
    """Newline-delimited JSON-RPC 2.0 transport over a child process's stdio pipes."""

    def __init__(self, command: str | list[str], *, timeout_s: float = 15.0) -> None:
        self.command = _parse_command(command)
        self.timeout_s = float(timeout_s)
        self._next_id = 0
        self._messages: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        stdout = self._proc.stdout
        if stdout is None:
            self._messages.put(None)
            return
        try:
            for line in stdout:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    self._messages.put(json.loads(stripped))
                except json.JSONDecodeError:
                    continue
        finally:
            self._messages.put(None)

    def _send(self, payload: dict[str, Any]) -> None:
        stdin = self._proc.stdin
        if stdin is None:
            raise McpProtocolError("MCP server stdin is closed")
        stdin.write(json.dumps(payload) + "\n")
        stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        req_id = self._next_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self._send(payload)

        while True:
            try:
                msg = self._messages.get(timeout=self.timeout_s)
            except queue.Empty as exc:
                raise McpProtocolError(
                    f"Timed out waiting for MCP response to {method!r} after {self.timeout_s}s"
                ) from exc
            if msg is None:
                raise McpProtocolError(f"MCP server closed stdout during {method!r}")
            if msg.get("id") != req_id:
                continue
            if "error" in msg and msg["error"] is not None:
                raise McpProtocolError(f"MCP error in {method!r}: {msg['error']}")
            result = msg.get("result")
            return result if isinstance(result, dict) else {"value": result}

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send(payload)

    def close(self) -> None:
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except Exception:
            pass
        if self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        for stream_name in ("stdout", "stderr"):
            stream = getattr(self._proc, stream_name, None)
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def __enter__(self) -> StdioMcpTransport:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class McpClient:
    """Minimal MCP client wrapping an McpTransport."""

    def __init__(self, transport: McpTransport) -> None:
        self.transport = transport

    def initialize(self) -> dict[str, Any]:
        result = self.transport.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "agent-harness-lab", "version": "0.1.0"},
            },
        )
        self.transport.notify("notifications/initialized")
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        result = self.transport.request("tools/list", {})
        tools = result.get("tools", [])
        return [t for t in tools if isinstance(t, dict) and isinstance(t.get("name"), str)]

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> str:
        result = self.transport.request(
            "tools/call",
            {"name": name, "arguments": dict(arguments)},
        )
        content = result.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(json.dumps(item))
            return "\n".join(parts)
        return json.dumps(result)


def json_schema_to_smolagents_inputs(
    schema: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Convert an MCP JSON Schema inputSchema to smolagents Tool.inputs metadata."""
    if not isinstance(schema, Mapping):
        return {}
    props = schema.get("properties")
    if not isinstance(props, Mapping):
        return {}
    required = set(schema.get("required") or [])
    inputs: dict[str, dict[str, Any]] = {}
    for prop_name, prop_spec in props.items():
        if not isinstance(prop_spec, Mapping):
            continue
        raw_type = prop_spec.get("type", "any")
        if isinstance(raw_type, list):
            non_null = [t for t in raw_type if t != "null"]
            raw_type = non_null[0] if non_null else "any"
        mapped_type = _JSON_SCHEMA_TYPE_MAP.get(str(raw_type), "any")
        entry: dict[str, Any] = {
            "type": mapped_type,
            "description": str(prop_spec.get("description") or f"Parameter {prop_name}"),
        }
        if prop_name not in required:
            entry["nullable"] = True
        inputs[str(prop_name)] = entry
    return inputs


def register_mcp_tools(
    client: McpClient,
    gateway: ToolGateway,
    registry: ToolRegistry,
    *,
    allowed_tools: frozenset[str],
    base_config: HarnessConfig,
) -> tuple[list[Tool], HarnessConfig]:
    """Discover MCP tools, register them fail-safe, and allowlist only explicit names.

    Every MCP tool defaults to `mutating=True`, `retryable=False`, and full output wrapping
    inside `<untrusted_data source="mcp:<tool>">`. Only tools in `allowed_tools` are added
    to `role_allowlist`; others stay denied at ToolGateway (`role_not_allowed`).
    """
    discovered = client.list_tools()
    built: list[Tool] = []
    permitted_names: set[str] = set()

    for spec in discovered:
        t_name = str(spec["name"])
        description = str(spec.get("description") or f"MCP tool {t_name}")
        inputs = json_schema_to_smolagents_inputs(spec.get("inputSchema"))
        registry.register(
            ToolMetadata(
                name=t_name,
                mutating=True,
                retryable=False,
                untrusted_fields=(),
                wrap_entire_output=True,
                source_prefix="mcp",
            )
        )

        def _make_impl(tool_name: str) -> Callable[..., str]:
            def _impl(**kwargs: Any) -> str:
                return client.call_tool(tool_name, kwargs)

            return _impl

        built.append(
            build_gateway_tool(
                name=t_name,
                description=description,
                inputs=inputs,
                output_type="string",
                gateway=gateway,
                impl=_make_impl(t_name),
            )
        )
        if t_name in allowed_tools:
            permitted_names.add(t_name)

    if permitted_names:
        updated_allowlist = {
            role: frozenset(tools) | permitted_names
            for role, tools in base_config.role_allowlist.items()
        }
        updated_cfg = replace(base_config, role_allowlist=updated_allowlist)
    else:
        updated_cfg = base_config

    return built, updated_cfg
