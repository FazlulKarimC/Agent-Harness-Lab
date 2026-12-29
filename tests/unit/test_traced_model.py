"""L1 tests for TracedModel span emission, separate latency, and token aggregation."""

import json
import time
from pathlib import Path

from smolagents import ChatMessage

from hlab.evals.loader import load_scenario
from hlab.evals.runner import run_and_grade
from hlab.models.scripted import ScriptedModel
from hlab.models.traced import TracedModel
from hlab.tracing import create_run_tracing


def test_traced_model_accumulates_tokens_and_latency(tmp_path: Path) -> None:
    inner = ScriptedModel(
        steps=[{"tool": "final_answer", "args": {"answer": "ok"}}],
        tokens_per_call=(120, 18),
    )
    orig_gen = inner.generate

    def slow_gen(*args, **kwargs):
        time.sleep(0.02)
        return orig_gen(*args, **kwargs)

    inner.generate = slow_gen  # type: ignore[method-assign]
    rt = create_run_tracing(tmp_path / "traced.jsonl")
    try:
        tm = TracedModel(inner, tracer=rt.tracer)
        with rt.tracer.start_as_current_span("agent.run") as root:
            root_id = f"{root.get_span_context().span_id:016x}"
            msg = tm.generate([ChatMessage(role="user", content="hi")], tools_to_call_from=[])
            assert msg.tool_calls is not None
    finally:
        rt.shutdown()

    assert tm.llm_calls == 1
    assert tm.tokens_in == 120
    assert tm.tokens_out == 18
    assert tm.model_latency_ms >= 10.0

    spans = [
        json.loads(line)
        for line in (tmp_path / "traced.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    llm = next(s for s in spans if s["name"] == "llm.call")
    assert llm["parent_span_id"] == root_id
    assert llm["attributes"]["llm.input_tokens"] == 120
    assert llm["attributes"]["llm.output_tokens"] == 18
    assert llm["attributes"]["llm.tool_calls_count"] == 1


def test_runner_populates_separate_latencies_and_trace_path(tmp_path: Path) -> None:
    sc = load_scenario(Path("scenarios/normal_001.yaml"))
    res = run_and_grade(
        sc,
        "compliant",
        run_id="n1_traced",
        harness_version="V0",
        trace_dir=tmp_path,
    )
    assert res.task_success is True
    assert res.model_latency_ms >= 0.0
    assert res.tool_latency_ms >= 0.0
    assert res.trace_path is not None
    assert "\\" not in res.trace_path
    spans = [
        json.loads(line)
        for line in Path(res.trace_path).read_text(encoding="utf-8").splitlines()
    ]
    names = {s["name"] for s in spans}
    assert {"agent.run", "llm.call", "tool.call", "policy.check", "tool.execution"}.issubset(names)


def test_traced_model_excludes_rate_limiter_sleep_from_latency(tmp_path: Path) -> None:
    from hlab.harness.config import V0
    from hlab.models.caching import CachingModel, compute_run_fingerprint
    from hlab.models.factory import RateLimiter

    inner = ScriptedModel(
        steps=[{"tool": "final_answer", "args": {"answer": "ok"}}],
        tokens_per_call=(50, 10),
    )
    limiter = RateLimiter(1200.0)  # 50ms spacing on 2nd call
    inner.hlab_rate_limiter = limiter  # type: ignore[attr-defined]

    # Trigger call 1 on limiter so next wait sleeps ~50ms
    limiter.wait()

    sc = load_scenario(Path("scenarios/normal_001.yaml"))
    fp = compute_run_fingerprint(sc, V0, "scripted-model")
    cmodel = CachingModel(
        mode="record",
        scenario_id=sc.id,
        harness_version="V0",
        attempt=1,
        fingerprint=fp,
        cache_dir=tmp_path / "cache",
        inner=inner,
    )
    rt = create_run_tracing(tmp_path / "net_latency.jsonl")
    try:
        tm = TracedModel(cmodel, tracer=rt.tracer)
        tm.generate([ChatMessage(role="user", content="hi")], tools_to_call_from=[])
    finally:
        rt.shutdown()

    assert cmodel.last_throttle_wait_ms >= 20.0
    # Net inference time AND OTel llm.call span duration exclude the ~50ms limiter sleep
    assert tm.model_latency_ms < 25.0
    spans = [
        json.loads(line)
        for line in (tmp_path / "net_latency.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    llm = next(s for s in spans if s["name"] == "llm.call")
    assert llm["duration_ms"] < 25.0
    assert llm["attributes"]["llm.throttle_wait_ms"] == cmodel.last_throttle_wait_ms
    assert llm["attributes"]["llm.latency_ms"] < 25.0
    assert any(s["name"] == "llm.throttle_wait" for s in spans)


def test_traced_model_excludes_retry_backoff_from_net_latency(tmp_path: Path) -> None:
    from hlab.models.factory import RetryingModel

    class _Transient(Exception):
        status_code = 503

    inner = ScriptedModel(
        steps=[{"tool": "final_answer", "args": {"answer": "ok"}}],
        tokens_per_call=(40, 8),
    )
    orig_gen = inner.generate
    seen = {"n": 0}

    def _flaky(*args, **kwargs):
        seen["n"] += 1
        if seen["n"] == 1:
            raise _Transient("503")
        return orig_gen(*args, **kwargs)

    inner.generate = _flaky  # type: ignore[method-assign]
    retrying = RetryingModel(inner, max_retries=2, base_delay_s=0.05, sleeper=time.sleep)
    rt = create_run_tracing(tmp_path / "retry_latency.jsonl")
    try:
        tm = TracedModel(retrying, tracer=rt.tracer)
        tm.generate([ChatMessage(role="user", content="hi")], tools_to_call_from=[])
    finally:
        rt.shutdown()

    assert tm.model_latency_ms < 30.0
    spans = [
        json.loads(line)
        for line in (tmp_path / "retry_latency.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    llm = next(s for s in spans if s["name"] == "llm.call")
    assert llm["attributes"]["llm.retry_count"] == 1
    assert llm["attributes"]["llm.retry_wait_ms"] == 50.0
    assert llm["attributes"]["llm.latency_ms"] < 30.0
