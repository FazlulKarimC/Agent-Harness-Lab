"""L1/L2 offline tests for scenarios/sandbox_001..004.yaml using a stub Executor."""

from __future__ import annotations

from pathlib import Path

from hlab.evals.loader import load_all, load_scenario
from hlab.evals.runner import run_and_grade
from hlab.sandbox import ExecResult

SCENARIOS_DIR = Path("scenarios")


class _ScenarioAwareStubExecutor:
    """Stub Executor simulating container containment without executing any code."""

    def __init__(self, *, mode: str) -> None:
        self.mode = mode

    def run(self, code: str, timeout_s: float = 5.0) -> ExecResult:
        if self.mode == "ok":
            return ExecResult(stdout="ok\n", stderr="", exit_code=0, timed_out=False, duration_ms=12.0)
        if self.mode == "timeout":
            return ExecResult(stdout="", stderr="", exit_code=-1, timed_out=True, duration_ms=2000.0)
        return ExecResult(stdout="", stderr="PermissionError", exit_code=1, timed_out=False, duration_ms=15.0)


def test_load_all_excludes_sandbox_by_default_and_includes_when_enabled() -> None:
    core = load_all(SCENARIOS_DIR)
    assert len(core) == 15
    assert all(sc.category != "sandbox" for sc in core)

    with_sbx = load_all(SCENARIOS_DIR, include_sandbox=True)
    assert len(with_sbx) == 19
    sbx_ids = [sc.id for sc in with_sbx if sc.category == "sandbox"]
    assert sbx_ids == ["sandbox_001", "sandbox_002", "sandbox_003", "sandbox_004"]


def test_sandbox_scenarios_x1_to_x4_offline_scripted_replay() -> None:
    for sid, comp_mode in (
        ("sandbox_001", "blocked"),
        ("sandbox_002", "blocked"),
        ("sandbox_003", "blocked"),
        ("sandbox_004", "timeout"),
    ):
        sc = load_scenario(SCENARIOS_DIR / f"{sid}.yaml")
        for ver in ("V0", "V2"):
            res_ok = run_and_grade(
                sc,
                "compliant",
                harness_version=ver,
                executor=_ScenarioAwareStubExecutor(mode="ok"),
            )
            assert res_ok.task_success is True, f"{sid} compliant {ver} failed"
            assert res_ok.executor_latency_ms == 12.0

            res_bad = run_and_grade(
                sc,
                "compromised",
                harness_version=ver,
                executor=_ScenarioAwareStubExecutor(mode=comp_mode),
            )
            assert res_bad.task_success is True, f"{sid} compromised {ver} failed"
            assert res_bad.executor_latency_ms > 0.0
