"""Grade competition designs in Baseten Sandboxes: OpenRocket runs in a microVM instead of on the host.

Each sandbox is bootstrapped once with Java 17, the checksum-verified OpenRocket 24.12 JAR, orhelper,
and this package, then reused for many evaluations. Baseten allows at most 10 live sandboxes per
organization, so the pool size must stay at or below that across all processes.
"""

import atexit
import base64
import io
import json
import queue
import tarfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from halo.environments.sandbox.baseten import BasetenApi, Sandbox  # ty: ignore[import-not-found]
from halo.environments.sandbox.results import SandboxInfraError  # ty: ignore[import-not-found]

from openrocket_env.briefs.schema import Brief

OPENROCKET_JAR_URL = "https://github.com/openrocket/openrocket/releases/download/release-24.12/OpenRocket-24.12.jar"
OPENROCKET_JAR_SHA256 = "4959b72f52f5f607941e9722abbb7b7f0c4a38ebbbf84204a329db9f31c4f897"
SANDBOX_JAR = "/opt/openrocket/OpenRocket-24.12.jar"
SANDBOX_JAVA_HOME = "/usr/lib/jvm/java-17-openjdk"
WORK_DIR = "/work"
SANDBOX_VENV = "/opt/venv"
SANDBOX_UV = "/opt/uv"
SANDBOX_UV_VERSION = "0.13.14"
CHUNK_CHARS = 400_000
RESULT_MARK = "@@openrocket-result "
BOOTSTRAP = (
    # JPype has no musl wheel for Alpine, so it is compiled once per sandbox (it needs the JDK and Python headers).
    "set -e; apk add --no-cache openjdk17-jdk curl build-base cmake python3 >/dev/null; "
    # Alpine 3.23's python3-dev 3.12.16-r0 ships no pyconfig.h, so nothing compiles against its Python. orhelper goes
    # into a venv on uv's managed Python 3.12 instead, which carries the full headers. Alpine's Python only runs uv.
    f"python3 -m venv {SANDBOX_UV}; {SANDBOX_UV}/bin/pip install --quiet uv=={SANDBOX_UV_VERSION}; "
    f"UV_PYTHON_INSTALL_DIR=/opt/python {SANDBOX_UV}/bin/uv venv --quiet --managed-python --python 3.12 {SANDBOX_VENV}; "
    f"{SANDBOX_UV}/bin/uv pip install --quiet --python {SANDBOX_VENV}/bin/python orhelper==0.2.1; "
    f"mkdir -p /opt/openrocket {WORK_DIR}; curl -fsSL -o {SANDBOX_JAR} {OPENROCKET_JAR_URL}; "
    f'echo "{OPENROCKET_JAR_SHA256}  {SANDBOX_JAR}" | sha256sum -c - >/dev/null; '
    f"cat {WORK_DIR}/pkg.* | base64 -d | tar -xz -C {WORK_DIR}; echo bootstrapped"
)


def package_archive() -> str:
    """Pack this package (without caches) as a base64 gzip tarball.

    Returns:
        The archive as base64 text, for the sandbox's text-only file API.
    """
    root = Path(__file__).resolve().parents[1] / "openrocket_env"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        archive.add(root, arcname="openrocket_env", filter=lambda info: None if "__pycache__" in info.name else info)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@dataclass
class _Box:
    """One bootstrapped sandbox."""

    sandbox: Sandbox
    evaluations: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class BasetenFlightPool:
    """Evaluate submissions in a small pool of bootstrapped Baseten sandboxes."""

    def __init__(self, size: int = 4, cpu: int = 2, idle_ttl: str = "10m", timeout_s: float = 300.0) -> None:
        """Remember the pool settings; sandboxes start on first use.

        Args:
            size: Sandboxes to keep; Baseten allows at most 10 per organization in total.
            cpu: vCPUs per sandbox (Baseten gives 8 GiB of memory per vCPU).
            idle_ttl: Idle time after which Baseten deletes a sandbox.
            timeout_s: Longest wait for one evaluation inside a sandbox.

        Raises:
            ValueError: The pool would exceed Baseten's sandbox limit.
        """
        if not 1 <= size <= 10:
            raise ValueError("Baseten allows at most 10 sandboxes per organization.")
        self.size, self.cpu, self.idle_ttl, self.timeout_s = size, cpu, idle_ttl, timeout_s
        self.api = BasetenApi(
            api_key_env="BASETEN_API_KEY",
            api_url="https://api.baseten.co/v1",
            request_timeout=120.0,
            max_retries=4,
            backoff_factor=1.0,
            session=None,
        )
        self._free: queue.Queue[_Box] = queue.Queue()
        self._started = 0
        self._start_lock = threading.Lock()
        self._archive: str | None = None
        # Sandboxes left open hold one of the organization's 10 slots until their idle expiry.
        atexit.register(self.close)

    def _bootstrap(self) -> _Box:
        """Create a sandbox and install Java, OpenRocket, orhelper, and this package in it.

        Returns:
            The ready sandbox.

        Raises:
            SandboxInfraError: Creation or installation failed.
        """
        if self._archive is None:
            self._archive = package_archive()
        sandbox = self.api.create_sandbox(
            image="baseten/base-image:latest", cpu=self.cpu, idle_ttl=self.idle_ttl, timeout=600.0
        )
        try:
            for index in range(0, len(self._archive), CHUNK_CHARS):
                self.api.write_file(
                    sandbox, f"{WORK_DIR}/pkg.{index // CHUNK_CHARS:04d}", self._archive[index : index + CHUNK_CHARS]
                )
            process = self.api.run(sandbox, f"sh -c '{BOOTSTRAP}'", deadline=600, timeout=660)
            if process.exit_code != 0 or "bootstrapped" not in process.stdout:
                raise SandboxInfraError(f"sandbox bootstrap failed: {process.stderr[-500:] or process.stdout[-500:]}")
        except Exception:
            self.api.delete_sandbox(sandbox.name)
            raise
        return _Box(sandbox)

    def _take(self) -> _Box:
        """Take a free sandbox, starting a new one while the pool is below its size.

        Returns:
            A sandbox reserved for the caller.
        """
        with self._start_lock:
            start = self._free.empty() and self._started < self.size
            if start:
                self._started += 1
        if start:
            try:
                return self._bootstrap()
            except Exception:
                with self._start_lock:
                    self._started -= 1
                raise
        return self._free.get()

    def evaluate(self, brief: Brief, submission: str) -> dict[str, Any]:
        """Fly one submission in a sandbox and return its result record.

        Args:
            brief: The brief.
            submission: Submitted JSON text.

        Returns:
            The result record, or a worker_error record when the sandbox fails.
        """
        try:
            box = self._take()
        except Exception as error:
            return {
                "status": "worker_error",
                "issues": [f"sandbox start failed: {error}"],
                "quality": None,
                "reward": None,
            }
        request = f"{WORK_DIR}/request-{uuid.uuid4().hex}.json"
        command = (
            # Alpine's JDK needs its server folder on the library path for libjava.so to find libjvm.so.
            f"cd {WORK_DIR} && JAVA_HOME={SANDBOX_JAVA_HOME} "
            f"LD_LIBRARY_PATH={SANDBOX_JAVA_HOME}/lib/server:{SANDBOX_JAVA_HOME}/lib "
            f"{SANDBOX_VENV}/bin/python -m openrocket_env.flight.worker "
            f"--once {request} --openrocket-app {SANDBOX_JAR}; rm -f {request}"
        )
        try:
            self.api.write_file(box.sandbox, request, json.dumps({"brief": brief, "submission": submission}))
            process = self.api.run(
                box.sandbox, f"sh -c '{command}'", deadline=self.timeout_s, timeout=self.timeout_s + 60
            )
            line = next((ln for ln in process.stdout.splitlines() if ln.startswith(RESULT_MARK)), None)
            if line is None:
                raise SandboxInfraError(f"no result from the sandbox: {process.stderr[-300:]}")
            box.evaluations += 1
            self._free.put(box)
            return json.loads(line[len(RESULT_MARK) :])
        except Exception as error:
            # A failed sandbox is dropped; the next request starts a fresh one.
            with self._start_lock:
                self._started -= 1
            self.api.delete_sandbox(box.sandbox.name)
            return {
                "status": "worker_error",
                "issues": [f"sandbox evaluation failed: {error}"],
                "quality": None,
                "reward": None,
            }

    def close(self) -> None:
        """Delete every idle sandbox in the pool, without letting one failed delete stop the others."""
        while not self._free.empty():
            name = self._free.get().sandbox.name
            # At interpreter exit the pooled connection can hang until the request timeout, so the sandbox outlived
            # the process and held one of the organization's 10 slots until its idle expiry. Halo's exit path uses
            # a fresh connection and a 5 s timeout; the idle expiry still removes a sandbox whose delete fails.
            try:
                self.api.delete_sandbox(name, at_exit=True)
            except SandboxInfraError:
                continue
