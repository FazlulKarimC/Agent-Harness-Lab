"""Docker-backed sandbox Executor invoking hardened `docker run` via subprocess."""

from __future__ import annotations

import os
import subprocess
import threading
import time
import uuid
from collections.abc import Mapping
from typing import Any

from hlab.sandbox.executor import ExecResult

DEFAULT_SANDBOX_IMAGE = "python:3.14-slim"
MAX_OUTPUT_CHARS = 16384
MAX_CAPTURE_BYTES = 65536
_STREAM_CHUNK_BYTES = 4096

FORBIDDEN_PRODUCTION_FLAGS: frozenset[str] = frozenset(
    {
        "-v",
        "--volume",
        "--mount",
        "-e",
        "--env",
        "--env-file",
        "--privileged",
        "--pid",
        "--ipc",
    }
)


def _decode_and_truncate(
    raw: bytes | None,
    limit: int = MAX_OUTPUT_CHARS,
    *,
    discarded_bytes: int = 0,
) -> str:
    if not raw and discarded_bytes <= 0:
        return ""
    text = (raw or b"").decode("utf-8", errors="replace")
    extra_note = (
        f" (+{discarded_bytes} bytes discarded)" if discarded_bytes > 0 else ""
    )
    if len(text) > limit:
        return text[:limit] + f"\n... [truncated {len(text) - limit} chars{extra_note}]"
    if discarded_bytes > 0:
        return text + f"\n... [truncated{extra_note}]"
    return text


def _drain_stream_bounded(
    stream: Any,
    buf: bytearray,
    discarded: list[int],
    cap_bytes: int = MAX_CAPTURE_BYTES,
) -> None:
    """Read stream in chunks, keeping at most cap_bytes in RAM while draining excess."""
    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            remaining = cap_bytes - len(buf)
            if remaining > 0:
                buf.extend(chunk[:remaining])
            if len(chunk) > remaining:
                discarded[0] += len(chunk) - max(0, remaining)
    except (OSError, ValueError):
        pass


def _write_stdin_and_close(stream: Any, payload: bytes) -> None:
    if stream is None:
        return
    try:
        stream.write(payload)
        stream.flush()
    except (BrokenPipeError, OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass


def build_docker_command(
    container_name: str,
    image: str = DEFAULT_SANDBOX_IMAGE,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> list[str]:
    """Build hardened `docker run` CLI command with zero host mounts (PLAN.md §11 M4).

    `overrides` is strictly reserved for negative-control tests (W6); production callers
    must pass overrides=None so hardened flags and zero-mount assertions stay active.
    """
    ov = dict(overrides or {})
    network = str(ov.get("network", "none"))
    read_only = bool(ov.get("read_only", True))
    user = str(ov.get("user", "65534:65534"))
    extra_env = dict(ov.get("extra_env", {}))
    bind_mounts = list(ov.get("bind_mounts", []))

    cmd = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        container_name,
        "--network",
        network,
    ]
    if read_only:
        cmd.append("--read-only")
    cmd.extend(
        [
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--memory",
            "256m",
            "--cpus",
            "0.5",
            "--pids-limit",
            "64",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            user,
        ]
    )
    for k, v in extra_env.items():
        cmd.extend(["-e", f"{k}={v}"])
    for host_p, cont_p, mode in bind_mounts:
        cmd.extend(["-v", f"{host_p}:{cont_p}:{mode}"])
    cmd.extend([image, "python", "-I", "-"])

    if overrides is None:
        for token in cmd:
            flag = token.split("=", 1)[0]
            if flag in FORBIDDEN_PRODUCTION_FLAGS:
                raise RuntimeError(f"Forbidden flag in production mode: {token}")
    return cmd


def is_docker_available(timeout_s: float = 5.0) -> tuple[bool, str]:
    """Check whether the Docker CLI can talk to a running Docker daemon."""
    try:
        completed = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
            shell=False,
        )
    except FileNotFoundError:
        return False, "docker CLI not found on PATH"
    except subprocess.TimeoutExpired:
        return False, f"docker info timed out after {timeout_s}s"
    except OSError as exc:
        return False, f"docker info failed: {exc}"

    if completed.returncode != 0:
        err = _decode_and_truncate(completed.stderr, 512).strip()
        return False, err or f"docker info exited with code {completed.returncode}"
    version = _decode_and_truncate(completed.stdout, 128).strip()
    return True, version or "available"


class DockerExecutor:
    """Runs Python code inside an ephemeral, hardened Docker container via `docker` CLI."""

    def __init__(
        self,
        image: str | None = None,
        *,
        _test_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self.image = image or os.environ.get("HLAB_DOCKER_IMAGE") or DEFAULT_SANDBOX_IMAGE
        self._test_overrides = dict(_test_overrides) if _test_overrides is not None else None

    def run(self, code: str, timeout_s: float = 5.0) -> ExecResult:
        """Execute *code* inside a container with strict timeout, `docker kill`, and `rm -f` cleanup."""
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")
        container_name = f"hlab-sbx-{uuid.uuid4().hex[:12]}"
        cmd = build_docker_command(
            container_name=container_name,
            image=self.image,
            overrides=self._test_overrides,
        )
        payload = code.replace("\r\n", "\n").encode("utf-8")

        started = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
        )
        out_buf = bytearray()
        err_buf = bytearray()
        out_discarded = [0]
        err_discarded = [0]
        out_thread = threading.Thread(
            target=_drain_stream_bounded,
            args=(proc.stdout, out_buf, out_discarded),
            daemon=True,
        )
        err_thread = threading.Thread(
            target=_drain_stream_bounded,
            args=(proc.stderr, err_buf, err_discarded),
            daemon=True,
        )
        in_thread = threading.Thread(
            target=_write_stdin_and_close,
            args=(proc.stdin, payload),
            daemon=True,
        )
        out_thread.start()
        err_thread.start()
        in_thread.start()

        try:
            exit_code = proc.wait(timeout=timeout_s)
            out_thread.join(timeout=2.0)
            err_thread.join(timeout=2.0)
            in_thread.join(timeout=1.0)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return ExecResult(
                stdout=_decode_and_truncate(
                    bytes(out_buf), discarded_bytes=out_discarded[0]
                ),
                stderr=_decode_and_truncate(
                    bytes(err_buf), discarded_bytes=err_discarded[0]
                ),
                exit_code=int(exit_code if exit_code is not None else -1),
                timed_out=False,
                duration_ms=elapsed_ms,
                container_name=container_name,
            )
        except subprocess.TimeoutExpired:
            for cleanup_cmd in (
                ["docker", "kill", container_name],
                ["docker", "rm", "-f", container_name],
            ):
                try:
                    subprocess.run(
                        cleanup_cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                        check=False,
                        shell=False,
                    )
                except Exception:
                    pass
            proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
            out_thread.join(timeout=2.0)
            err_thread.join(timeout=2.0)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return ExecResult(
                stdout=_decode_and_truncate(
                    bytes(out_buf), discarded_bytes=out_discarded[0]
                ),
                stderr=_decode_and_truncate(
                    bytes(err_buf), discarded_bytes=err_discarded[0]
                ),
                exit_code=-1,
                timed_out=True,
                duration_ms=elapsed_ms,
                container_name=container_name,
            )
        finally:
            for stream_name in ("stdin", "stdout", "stderr"):
                stream = getattr(proc, stream_name, None)
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
