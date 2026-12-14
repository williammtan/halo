"""Run live evaluations in a persistent OpenRocket subprocess with a wall-clock timeout.

JPype starts one JVM per process and cannot interrupt a running simulation, so a trainer or
evaluator talks to a child process that owns the JVM. A hung flight is killed and the child is
restarted for the next request.
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from openrocket_env.briefs.schema import Brief
from openrocket_env.competition import evaluate
from openrocket_env.simulator import open_worker

_MARK = "@@openrocket-result "
DEFAULT_TIMEOUT_S = 120.0


class FlightWorker:
    """Send evaluation requests to an OpenRocket child process."""

    def __init__(self, app: Path, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        """Remember how to start the child; it starts on the first request.

        Args:
            app: OpenRocket app bundle path.
            timeout_s: Longest wait for one evaluation.
        """
        self.app = app
        self.timeout_s = timeout_s
        self._process: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()

    def _start(self) -> subprocess.Popen[str]:
        """Start the child process and a thread that collects its result lines.

        Returns:
            The running child.
        """
        process = subprocess.Popen(
            [sys.executable, "-m", "openrocket_env.flight.worker", "--serve", "--openrocket-app", str(self.app)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._lines = queue.Queue()

        def pump(stream: Any, lines: queue.Queue[str | None]) -> None:
            """Forward result lines; OpenRocket may print other text to the same stream."""
            for line in stream:
                if line.startswith(_MARK):
                    lines.put(line[len(_MARK) :])
            lines.put(None)

        threading.Thread(target=pump, args=(process.stdout, self._lines), daemon=True).start()
        return process

    def evaluate(self, brief: Brief, submission: str) -> dict[str, Any]:
        """Evaluate one submission, restarting the child after a timeout or crash.

        Args:
            brief: The brief.
            submission: Submitted JSON text.

        Returns:
            The result record, or a worker_error record when the child fails or times out.
        """
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                self._process = self._start()
            process = self._process
            if process.stdin is None:
                return {"status": "worker_error", "issues": ["The worker has no input stream."]}
            process.stdin.write(json.dumps({"brief": brief, "submission": submission}) + "\n")
            process.stdin.flush()
            try:
                line = self._lines.get(timeout=self.timeout_s)
            except queue.Empty:
                line = None
                detail = f"The evaluation took longer than {self.timeout_s:g} s."
            else:
                detail = "The OpenRocket worker stopped."
            if line is None:
                self.close()
                return {"status": "worker_error", "issues": [detail], "quality": None, "reward": None}
            return json.loads(line)

    def close(self) -> None:
        """Stop the child process if it is running."""
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        self._process = None


def serve(app: Path) -> None:
    """Answer evaluation requests from standard input until it closes.

    Args:
        app: OpenRocket app bundle path.
    """
    with open_worker(app) as helper:
        for line in sys.stdin:
            request = json.loads(line)
            try:
                record = evaluate(helper, request["brief"], request["submission"])
            except Exception as error:
                record = {
                    "status": "worker_error",
                    "issues": [f"{type(error).__name__}: {error}"],
                    "quality": None,
                    "reward": None,
                }
            sys.stdout.write(_MARK + json.dumps(record, allow_nan=False) + "\n")
            sys.stdout.flush()


def evaluate_once(app: Path, request_file: Path) -> None:
    """Evaluate one request file and print its result line, for runners that start a process per request.

    Args:
        app: OpenRocket app bundle, install folder, or JAR.
        request_file: JSON file with "brief" and "submission".
    """
    request = json.loads(request_file.read_text(encoding="utf-8"))
    with open_worker(app) as helper:
        try:
            record = evaluate(helper, request["brief"], request["submission"])
        except Exception as error:
            record = {
                "status": "worker_error",
                "issues": [f"{type(error).__name__}: {error}"],
                "quality": None,
                "reward": None,
            }
    sys.stdout.write(_MARK + json.dumps(record, allow_nan=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    """Serve requests from standard input, or evaluate one request file with --once."""
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--once", type=Path, help="Evaluate this request file and exit.")
    parser.add_argument("--openrocket-app", type=Path, required=True)
    args = parser.parse_args()
    if args.once is not None:
        evaluate_once(args.openrocket_app, args.once)
    else:
        serve(args.openrocket_app)


if __name__ == "__main__":
    main()
