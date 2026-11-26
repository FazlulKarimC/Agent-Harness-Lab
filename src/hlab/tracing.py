"""Manual OpenTelemetry tracing setup exporting spans to local JSONL files."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Tracer


class JsonlSpanExporter(SpanExporter):
    """Thread-safe OpenTelemetry SpanExporter writing one JSON line per span."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines: list[str] = []
        for span in spans:
            ctx = span.context
            start_ns = span.start_time or 0
            end_ns = span.end_time or start_ns
            record = {
                "trace_id": f"{ctx.trace_id:032x}" if ctx else None,
                "span_id": f"{ctx.span_id:016x}" if ctx else None,
                "parent_span_id": (
                    f"{span.parent.span_id:016x}" if span.parent is not None else None
                ),
                "name": span.name,
                "start_time_ns": start_ns,
                "end_time_ns": end_ns,
                "duration_ms": round((end_ns - start_ns) / 1_000_000.0, 3),
                "status": span.status.status_code.name,
                "attributes": dict(span.attributes or {}),
            }
            lines.append(json.dumps(record, default=str))
        if lines:
            with self._lock:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


@dataclass
class RunTracing:
    """Isolated per-run TracerProvider and JSONL trace handle."""

    provider: TracerProvider
    tracer: Tracer
    trace_path: Path

    def shutdown(self) -> None:
        self.provider.force_flush()
        self.provider.shutdown()


def create_run_tracing(trace_path: Path) -> RunTracing:
    """Create an isolated per-run TracerProvider writing spans to trace_path."""
    if trace_path.exists():
        trace_path.unlink()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(trace_path)))
    return RunTracing(
        provider=provider,
        tracer=provider.get_tracer("hlab"),
        trace_path=trace_path,
    )
