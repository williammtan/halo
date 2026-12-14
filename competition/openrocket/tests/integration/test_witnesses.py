"""Re-fly every saved tier 1 witness, and check the live flight worker."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from openrocket_env.briefs.load import get_brief, list_briefs
from openrocket_env.competition import evaluate
from openrocket_env.constants.briefs import SOLVED_QUALITY, TIER1_WITNESS_DIR
from openrocket_env.constants.simulation import DEFAULT_APP
from openrocket_env.flight.worker import FlightWorker

WITNESSES = sorted(TIER1_WITNESS_DIR.glob("*.json"))


def test_every_witness_names_a_brief() -> None:
    """Keep witnesses only for briefs that exist."""
    ids = {b["brief_id"] for b in list_briefs()}
    assert {path.stem for path in WITNESSES} <= ids


@pytest.mark.parametrize("path", WITNESSES, ids=[p.stem for p in WITNESSES])
def test_witness_passes_every_check(openrocket: Any, path: Path) -> None:
    """Fly the witness live: every check passes and it is Solved, as when it was found."""
    witness = json.loads(path.read_text())
    result = evaluate(openrocket, get_brief(witness["brief_id"]), json.dumps(witness["submission"]))
    assert result["status"] == "completed", result["score"]
    assert result["quality"] >= SOLVED_QUALITY
    assert result["quality"] == pytest.approx(witness["quality"], abs=1e-3)


def test_flight_worker_evaluates_and_recovers_from_a_timeout() -> None:
    """Evaluate in a child process, survive a timeout, and evaluate again."""
    if not WITNESSES:
        pytest.skip("No witness saved yet.")
    witness = json.loads(WITNESSES[0].read_text())
    brief, submission = get_brief(witness["brief_id"]), json.dumps(witness["submission"])
    worker = FlightWorker(Path(os.environ.get("OPENROCKET_APP", DEFAULT_APP)), timeout_s=180)
    try:
        assert worker.evaluate(brief, submission)["status"] == "completed"
        worker.timeout_s = 0.001
        assert worker.evaluate(brief, submission)["status"] == "worker_error"
        worker.timeout_s = 180
        assert worker.evaluate(brief, submission)["status"] == "completed"
    finally:
        worker.close()
