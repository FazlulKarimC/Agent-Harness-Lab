"""L1 and L2 tests for OpenTelemetry JSONL span exporting and context propagation."""

import contextvars
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hlab.tracing import create_run_tracing


def _read_spans(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_jsonl_exporter_parent_child_and_worker_thread_context(tmp_path: Path) -> None:
    trace_file = tmp_path / "run_1.jsonl"
    rt = create_run_tracing(trace_file)
    try:
        with rt.tracer.start_as_current_span("agent.run", attributes={"scenario_id": "n1"}) as root:
            root_span_id = f"{root.get_span_context().span_id:016x}"
            root_trace_id = f"{root.get_span_context().trace_id:032x}"
            ctx = contextvars.copy_context()
            with ThreadPoolExecutor(max_workers=1) as pool:
                def _worker() -> None:
                    with rt.tracer.start_as_current_span("tool.execution"):
                        pass

                pool.submit(ctx.run, _worker).result(timeout=2.0)
    finally:
        rt.shutdown()

    spans = _read_spans(trace_file)
    assert len(spans) == 2
    by_name = {s["name"]: s for s in spans}
    assert by_name["agent.run"]["parent_span_id"] is None
    assert by_name["agent.run"]["attributes"]["scenario_id"] == "n1"
    assert by_name["tool.execution"]["trace_id"] == root_trace_id
    assert by_name["tool.execution"]["parent_span_id"] == root_span_id


def test_consecutive_runs_have_isolated_trace_ids_and_files(tmp_path: Path) -> None:
    f1 = tmp_path / "a.jsonl"
    f2 = tmp_path / "b.jsonl"
    for path, name in ((f1, "run_a"), (f2, "run_b")):
        rt = create_run_tracing(path)
        with rt.tracer.start_as_current_span(name):
            pass
        rt.shutdown()

    s1 = _read_spans(f1)
    s2 = _read_spans(f2)
    assert [s["name"] for s in s1] == ["run_a"]
    assert [s["name"] for s in s2] == ["run_b"]
    assert s1[0]["trace_id"] != s2[0]["trace_id"]
