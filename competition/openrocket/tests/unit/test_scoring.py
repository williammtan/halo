"""Check the altitude reward and unscorable attempt handling."""

from pathlib import Path

import pytest

from openrocket_env.constants.kit import STARTER_TASK
from openrocket_env.environment import run_attempt
from openrocket_env.scoring import score_attempt
from openrocket_env.tasks import load_task


@pytest.mark.parametrize(
    ("peak", "error", "reward"),
    [(50.0, 0.0, 1.0), (49.0, 1.0, 0.5), (51.0, 1.0, 0.5), (52.0, 2.0, 1.0 / 3.0)],
)
def test_reward_tracks_absolute_target_error(peak: float, error: float, reward: float) -> None:
    """Reward smaller misses equally above and below the target."""
    result = score_attempt(50.0, {"status": "completed", "peak_altitude_m": peak})
    assert result == {"target_peak_altitude_m": 50.0, "altitude_error_m": error, "reward": reward}


@pytest.mark.parametrize("status", ["simulation_failed", "worker_error"])
def test_failed_evaluation_is_unscorable(status: str) -> None:
    """Exclude failed evaluations from the numeric reward signal."""
    result = score_attempt(50.0, {"status": status, "peak_altitude_m": None})
    assert result["altitude_error_m"] is None
    assert result["reward"] is None


def test_scored_invalid_submission_earns_zero(tmp_path: Path) -> None:
    """Record a zero reward when the model submits invalid part choices."""
    result = run_attempt(load_task(STARTER_TASK), "{}", tmp_path / "attempt", tmp_path / "missing.app", score=True)
    assert result["status"] == "invalid_submission"
    assert result["altitude_error_m"] is None
    assert result["reward"] == 0.0
