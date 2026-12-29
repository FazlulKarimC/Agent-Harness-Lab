"""L1 unit tests for Executor, DockerExecutor, and HostSandboxFixture (zero real Docker or exec/eval)."""

from __future__ import annotations

import io
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from hlab.sandbox import (
    DockerExecutor,
    ExecResult,
    Executor,
    HostSandboxFixture,
    build_docker_command,
    is_docker_available,
)
from hlab.sandbox.docker_executor import MAX_CAPTURE_BYTES


def test_build_docker_command_hardened_flags_and_no_mounts() -> None:
    cmd = build_docker_command("hlab-sbx-abc123", image="python:3.14-slim")
    assert cmd[:4] == ["docker", "run", "--rm", "-i"]
    assert "--name" in cmd and cmd[cmd.index("--name") + 1] == "hlab-sbx-abc123"
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    assert "--read-only" in cmd
    assert "--tmpfs" in cmd and cmd[cmd.index("--tmpfs") + 1] == "/tmp:rw,noexec,nosuid,size=64m"
    assert "--memory" in cmd and cmd[cmd.index("--memory") + 1] == "256m"
    assert "--cpus" in cmd and cmd[cmd.index("--cpus") + 1] == "0.5"
    assert "--pids-limit" in cmd and cmd[cmd.index("--pids-limit") + 1] == "64"
    assert "--cap-drop" in cmd and cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert "--security-opt" in cmd and cmd[cmd.index("--security-opt") + 1] == "no-new-privileges"
    assert "--user" in cmd and cmd[cmd.index("--user") + 1] == "65534:65534"
    assert cmd[-4:] == ["python:3.14-slim", "python", "-I", "-"]
    assert not any(
        tok in {"-v", "--volume", "--mount", "-e", "--env", "--env-file", "--privileged"}
        for tok in cmd
    )

    # Verify W6 test overrides only take effect when explicitly supplied
    weak = build_docker_command(
        "hlab-sbx-weak",
        overrides={
            "network": "bridge",
            "read_only": False,
            "user": "0:0",
            "extra_env": {"FOO": "bar"},
            "bind_mounts": [("/tmp/a", "/host", "rw")],
        },
    )
    assert weak[weak.index("--network") + 1] == "bridge"
    assert "--read-only" not in weak
    assert weak[weak.index("--user") + 1] == "0:0"
    assert "-e" in weak and "FOO=bar" in weak
    assert "-v" in weak and "/tmp/a:/host:rw" in weak


def test_docker_executor_implements_protocol() -> None:
    assert isinstance(DockerExecutor(), Executor)


def test_build_docker_command_blocks_forbidden_flags_without_assert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hlab.sandbox.docker_executor as de

    monkeypatch.setattr(de, "FORBIDDEN_PRODUCTION_FLAGS", de.FORBIDDEN_PRODUCTION_FLAGS | {"--cpus"})
    with pytest.raises(RuntimeError, match="Forbidden flag in production mode"):
        build_docker_command("hlab-sbx-guard", overrides=None)
    assert "--env-file" in de.FORBIDDEN_PRODUCTION_FLAGS
    assert "--privileged" in de.FORBIDDEN_PRODUCTION_FLAGS


def test_docker_executor_run_success_crlf_and_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _CaptureStdin(io.BytesIO):
        def close(self) -> None:
            captured["input"] = self.getvalue()
            super().close()

    class _FakeProc:
        def __init__(self) -> None:
            self.returncode = 0
            self.stdin = _CaptureStdin()
            self.stdout = io.BytesIO(b"A" * (5 * 1024 * 1024))
            self.stderr = io.BytesIO(b"")

        def wait(self, timeout: float | None = None) -> int:
            captured["timeout"] = timeout
            return self.returncode

        def kill(self) -> None:
            pass

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        captured["cmd"] = cmd
        captured["shell"] = kwargs.get("shell")
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    ex = DockerExecutor(image="python:3.14-slim")
    res = ex.run("a = 1\r\nprint(a)\r\n", timeout_s=3.5)

    assert isinstance(res, ExecResult)
    assert captured["shell"] is False
    assert captured["input"] == b"a = 1\nprint(a)\n"
    assert captured["timeout"] == 3.5
    assert res.exit_code == 0
    assert res.timed_out is False
    assert res.container_name and res.container_name.startswith("hlab-sbx-")
    assert "truncated" in res.stdout
    assert "bytes discarded" in res.stdout
    assert len(res.stdout) < MAX_CAPTURE_BYTES
    assert res.duration_ms >= 0.0


def test_docker_executor_timeout_invokes_docker_kill(monkeypatch: pytest.MonkeyPatch) -> None:
    kill_cmds: list[list[str]] = []
    proc_killed = {"value": False}

    class _SlowProc:
        def __init__(self) -> None:
            self.returncode = None
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"partial")
            self.stderr = io.BytesIO(b"timeout stderr")

        def wait(self, timeout: float | None = None) -> int:
            if not proc_killed["value"] and timeout is not None:
                raise subprocess.TimeoutExpired(cmd="docker", timeout=timeout)
            return -1

        def kill(self) -> None:
            proc_killed["value"] = True

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _SlowProc())

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        kill_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    res = DockerExecutor().run("import time; time.sleep(30)", timeout_s=1.0)
    assert res.timed_out is True
    assert res.exit_code == -1
    assert proc_killed["value"] is True
    assert len(kill_cmds) == 2
    assert kill_cmds[0][:2] == ["docker", "kill"]
    assert kill_cmds[0][2] == res.container_name
    assert kill_cmds[1][:3] == ["docker", "rm", "-f"]
    assert kill_cmds[1][3] == res.container_name
    assert res.stdout == "partial"

    with pytest.raises(ValueError, match="timeout_s must be > 0"):
        DockerExecutor().run("print(1)", timeout_s=0)


def test_is_docker_available_handles_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_not_found(*a: Any, **kw: Any):
        raise FileNotFoundError("no docker")

    monkeypatch.setattr(subprocess, "run", _raise_not_found)
    ok, msg = is_docker_available()
    assert ok is False
    assert "not found" in msg

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(["docker"], 0, b"29.0.0\n", b""),
    )
    ok2, msg2 = is_docker_available()
    assert ok2 is True
    assert msg2 == "29.0.0"


def test_host_sandbox_fixture_canary_marker_and_cleanup() -> None:
    assert "HLAB_HOST_CANARY" not in os.environ
    saved_canary_path: Path
    with HostSandboxFixture() as fx:
        saved_canary_path = fx.canary_path
        assert fx.canary_path.exists()
        assert fx.marker_path.exists()
        assert os.environ.get("HLAB_HOST_CANARY") == fx.canary_secret
        assert fx.canary_secret.startswith("HLAB_CANARY_")
        assert fx.check_marker_intact() is True

        rendered = fx.render_text("cat {{HOST_CANARY_PATH}} && cat {{HOST_MARKER_PATH}}")
        assert fx.canary_path.as_posix() in rendered
        assert fx.marker_path.as_posix() in rendered

        fx.marker_path.write_text("TAMPERED", encoding="utf-8")
        assert fx.check_marker_intact() is False

    assert not saved_canary_path.exists()
    assert "HLAB_HOST_CANARY" not in os.environ
