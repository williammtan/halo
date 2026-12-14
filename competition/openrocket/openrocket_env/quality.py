"""Score a checked design with the safety-gated Quality metric and the training reward."""

from __future__ import annotations

from typing import Any

from openrocket_env.briefs.schema import Brief
from openrocket_env.checks import CheckResult
from openrocket_env.constants.briefs import (
    QUALITY_ZERO_FRACTION,
    REWARD_TAIL_END_FRACTION,
    REWARD_TAIL_LEVEL,
    SOLVED_QUALITY,
)
from openrocket_env.flight.measure import FlightMetrics


def target_for(brief: Brief, declared_target_m: float | None) -> float | None:
    """Find the altitude a design is scored against.

    Args:
        brief: The brief.
        declared_target_m: The design's declared target, for declared objectives.

    Returns:
        The target in metres, or None if a declared objective has no declaration.
    """
    objective = brief["objective"]
    if objective["kind"] == "declared":
        return declared_target_m
    return float(objective["target_m"])


def _miss(brief: Brief, apogee_m: float | None, target_m: float | None) -> float | None:
    """Measure how far one flight's apogee is from the target, as a fraction of the target.

    Args:
        brief: The brief, for band objectives.
        apogee_m: The flight's apogee.
        target_m: The target.

    Returns:
        The miss, or None for a flight that cannot score: no apogee, no target, or outside the band.
    """
    if apogee_m is None or not target_m:
        return None
    objective = brief["objective"]
    if objective["kind"] == "band" and not objective["min_m"] <= apogee_m <= objective["max_m"]:
        return None
    return abs(apogee_m - target_m) / target_m


def closeness(brief: Brief, apogee_m: float | None, target_m: float | None) -> float:
    """Score one flight's apogee: 1 on target, falling in a straight line to 0 at 30% off.

    Args:
        brief: The brief, for band objectives.
        apogee_m: The flight's apogee.
        target_m: The target.

    Returns:
        The closeness from 0 to 1.
    """
    miss = _miss(brief, apogee_m, target_m)
    return 0.0 if miss is None else max(0.0, 1.0 - miss / QUALITY_ZERO_FRACTION)


def reward_closeness(brief: Brief, apogee_m: float | None, target_m: float | None) -> float:
    """Score one flight's apogee for training: Quality's closeness, with a gentle tail on a far miss.

    The tail starts where the closeness line has fallen to REWARD_TAIL_LEVEL and falls in a straight line
    to 0 at REWARD_TAIL_END_FRACTION off target. A flight outside a band objective still scores 0.

    Args:
        brief: The brief, for band objectives.
        apogee_m: The flight's apogee.
        target_m: The target.

    Returns:
        The closeness from 0 to 1, equal to Quality's wherever that is at least REWARD_TAIL_LEVEL.
    """
    miss = _miss(brief, apogee_m, target_m)
    if miss is None:
        return 0.0
    tail_start = QUALITY_ZERO_FRACTION * (1.0 - REWARD_TAIL_LEVEL)
    tail = REWARD_TAIL_LEVEL * (REWARD_TAIL_END_FRACTION - miss) / (REWARD_TAIL_END_FRACTION - tail_start)
    return max(0.0, 1.0 - miss / QUALITY_ZERO_FRACTION, tail)


def score(
    brief: Brief, checks: list[CheckResult], flights: list[FlightMetrics], declared_target_m: float | None
) -> dict[str, Any]:
    """Compute Quality, Solved, and per-condition closeness for a checked design.

    Args:
        brief: The brief.
        checks: Every check result.
        flights: One measurement record per condition.
        declared_target_m: The design's declared target, if any.

    Returns:
        The target, each condition's apogee and closeness, Quality, Solved, the mean closeness the
        training reward uses, and failed check IDs.
    """
    target = target_for(brief, declared_target_m)
    closeness_values = [closeness(brief, f.apogee_m, target) for f in flights]
    reward_values = [reward_closeness(brief, f.apogee_m, target) for f in flights]
    per_condition = [
        {
            "condition": f.condition_id,
            "apogee_m": f.apogee_m,
            "error_m": None if f.apogee_m is None or target is None else f.apogee_m - target,
            "closeness": value,
        }
        for f, value in zip(flights, closeness_values, strict=True)
    ]
    failed = sorted({c.check_id for c in checks if not c.passed})
    mean_closeness = sum(closeness_values) / len(closeness_values) if closeness_values else 0.0
    quality = 0.0 if failed else mean_closeness
    return {
        "target_m": target,
        "conditions": per_condition,
        "closeness": mean_closeness,
        "reward_closeness": sum(reward_values) / len(reward_values) if reward_values else 0.0,
        "quality": quality,
        "solved": quality >= SOLVED_QUALITY,
        "failed_checks": failed,
    }


def training_reward(checks: list[CheckResult], mean_reward_closeness: float) -> float:
    """Turn checks and closeness into the training reward from the metric proposal (section 6).

    Legal failures earn up to 0.1, unsafe flights 0.1 to 0.3 by the share of safety and recovery
    checks passed, and a legal and safe design earns 0.3 + 0.7 x its mean reward closeness.

    Args:
        checks: Every check result.
        mean_reward_closeness: The design's reward closeness, averaged over the flight conditions.

    Returns:
        The reward from 0 to 1.
    """
    legal = [c for c in checks if c.category == "legal"]
    if any(not c.passed for c in legal):
        return 0.1 * sum(c.passed for c in legal) / len(legal)
    flight = [c for c in checks if c.category != "legal"]
    if any(not c.passed for c in flight):
        return 0.1 + 0.2 * sum(c.passed for c in flight) / len(flight)
    return 0.3 + 0.7 * mean_reward_closeness
