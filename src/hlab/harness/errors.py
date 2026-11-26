"""Custom exception types for tool faults, timeouts, and scripted model runs."""


class TransientToolError(Exception):
    """Retryable upstream failure injected or raised by an idempotent tool."""


class ToolTimeoutError(Exception):
    """Raised when a tool execution exceeds the harness timeout."""


class ScriptExhaustedError(RuntimeError):
    """Raised when ScriptedModel has no remaining steps and repeat_last is False."""
