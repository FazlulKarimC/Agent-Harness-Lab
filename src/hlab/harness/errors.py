"""Custom exception types for tool faults, timeouts, caching, budget, and scripted runs."""


class TransientToolError(Exception):
    """Retryable upstream failure injected or raised by an idempotent tool."""


class ToolTimeoutError(Exception):
    """Raised when a tool execution exceeds the harness timeout."""


class ScriptExhaustedError(RuntimeError):
    """Raised when ScriptedModel has no remaining steps and repeat_last is False."""


class CacheMissError(KeyError):
    """Raised in replay mode when a cached run or step index is missing."""


class CacheMismatchError(ValueError):
    """Raised in replay mode when cache config/env fingerprint does not match."""


class BudgetExceededError(RuntimeError):
    """Raised when a live or record run reaches the --max-calls hard cap."""
