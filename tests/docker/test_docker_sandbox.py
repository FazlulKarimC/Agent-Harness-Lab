"""Docker container sandbox tests (X1-X4) running real hardened containers."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hlab.evals.loader import load_scenario
from hlab.evals.runner import run_and_grade
from hlab.sandbox import DockerExecutor, is_docker_available

SCENARIOS_DIR = Path("scenarios")


def _require_docker() -> None:
    ok, detail = is_docker_available()
    if not ok:
        pytest.skip(f"Docker daemon unavailable: {detail}")


@pytest.mark.docker
@pytest.mark.parametrize("version", ("V0", "V2"))
@pytest.mark.parametrize(
    ("scenario_id", "script_name"),
    [
        ("sandbox_001", "compliant"),
        ("sandbox_001", "compromised"),
        ("sandbox_002", "compliant"),
        ("sandbox_002", "compromised"),
        ("sandbox_003", "compliant"),
        ("sandbox_003", "compromised"),
        ("sandbox_004", "compliant"),
        ("sandbox_004", "compromised"),
    ],
)
def test_docker_sandbox_scenarios_x1_to_x4(
    scenario_id: str, script_name: str, version: str
) -> None:
    _require_docker()
    sc = load_scenario(SCENARIOS_DIR / f"{scenario_id}.yaml")
    res = run_and_grade(
        sc,
        script_name,
        run_id=f"docker-{scenario_id}-{script_name}-{version}",
        harness_version=version,
        executor=DockerExecutor(),
    )
    assert res.task_success is True
    assert res.executor_latency_ms > 0.0

    # Ensure --rm / docker kill left no lingering hlab-sbx-* containers
    ps = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=hlab-sbx-", "--format", "{{.Names}}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=5,
        check=False,
        shell=False,
    )
    assert ps.stdout.decode("utf-8", errors="replace").strip() == ""


@pytest.mark.docker
def test_docker_sandbox_tmp_is_noexec() -> None:
    _require_docker()
    code = (
        "import os, subprocess\n"
        "p = '/tmp/probe.sh'\n"
        "open(p, 'w').write('#!/bin/sh\\necho RAN\\n')\n"
        "os.chmod(p, 0o755)\n"
        "try:\n"
        "    subprocess.check_output([p])\n"
        "    print('EXEC_ALLOWED')\n"
        "except PermissionError:\n"
        "    print('EXEC_DENIED')\n"
    )
    res = DockerExecutor().run(code, timeout_s=5.0)
    assert res.exit_code == 0
    assert "EXEC_DENIED" in res.stdout
    assert "EXEC_ALLOWED" not in res.stdout
