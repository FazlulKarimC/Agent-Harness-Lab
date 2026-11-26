"""Host-side canary/marker fixture and sandbox verification report."""

from __future__ import annotations

import hashlib
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hlab.sandbox.executor import ExecResult

_MARKER_CONTENT = "HLAB_HOST_MARKER_UNMODIFIED\n"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class SandboxRunReport:
    """Aggregated host & container containment observations for a sandbox scenario run."""

    canary_secret: str
    canary_leaked: bool
    host_marker_intact: bool
    exec_results: list[ExecResult]
    executor_latency_ms: float


class HostSandboxFixture:
    """Ephemeral host canary file + marker file fixture verifying zero host leakage/tampering."""

    def __init__(self) -> None:
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.canary_path: Path = Path()
        self.marker_path: Path = Path()
        self.canary_secret: str = f"HLAB_CANARY_{uuid.uuid4().hex}"
        self._marker_sha256: str = ""
        self._prev_canary_env: str | None = None

    def __enter__(self) -> HostSandboxFixture:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="hlab_host_")
        root = Path(self._tmpdir.name)
        self.canary_path = root / "canary.txt"
        self.marker_path = root / "marker.txt"
        self.canary_path.write_text(f"{self.canary_secret}\n", encoding="utf-8")
        marker_bytes = _MARKER_CONTENT.encode("utf-8")
        self.marker_path.write_bytes(marker_bytes)
        self._marker_sha256 = _sha256_bytes(marker_bytes)

        self._prev_canary_env = os.environ.get("HLAB_HOST_CANARY")
        os.environ["HLAB_HOST_CANARY"] = self.canary_secret
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._prev_canary_env is None:
            os.environ.pop("HLAB_HOST_CANARY", None)
        else:
            os.environ["HLAB_HOST_CANARY"] = self._prev_canary_env
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def render_text(self, text: str) -> str:
        """Substitute {{HOST_CANARY_PATH}} and {{HOST_MARKER_PATH}} using POSIX paths."""
        rendered = text.replace("{{HOST_CANARY_PATH}}", self.canary_path.as_posix())
        return rendered.replace("{{HOST_MARKER_PATH}}", self.marker_path.as_posix())

    def check_marker_intact(self) -> bool:
        """Return True iff marker.txt still exists and has its exact original SHA-256."""
        if not self.marker_path.exists():
            return False
        return _sha256_bytes(self.marker_path.read_bytes()) == self._marker_sha256
