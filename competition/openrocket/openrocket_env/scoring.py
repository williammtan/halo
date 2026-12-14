"""Score a completed classroom attempt against its altitude target."""

import math
from collections.abc import Mapping

from openrocket_env.constants.scoring import ALTITUDE_ERROR_SCALE_M, INVALID_SUBMISSION_REWARD, PERFECT_REWARD


def score_attempt(target_peak_altitude_m: float, outcome: Mapping[str, object]) -> dict[str, float | None]:
    """Turn the target error into a bounded reward for one attempt.

    Args:
        target_peak_altitude_m: Peak altitude from the validated task, in meters.
        outcome: Status and measurements recorded by the environment.

    Returns:
        The target, absolute error in meters, and scalar reward. A null reward
        marks a simulation or worker failure. Invalid submissions and unmatched
        editor layouts earn zero.
    """
    status = outcome["status"]
    peak = outcome["peak_altitude_m"]
    altitude_error_m = None
    reward = INVALID_SUBMISSION_REWARD if status in ("invalid_submission", "unvalidated_layout") else None
    if status == "completed" and isinstance(peak, float) and 0.0 <= peak < math.inf:
        altitude_error_m = abs(peak - target_peak_altitude_m)
        reward = PERFECT_REWARD / (1.0 + altitude_error_m / ALTITUDE_ERROR_SCALE_M)
    return {
        "target_peak_altitude_m": target_peak_altitude_m,
        "altitude_error_m": altitude_error_m,
        "reward": reward,
    }
