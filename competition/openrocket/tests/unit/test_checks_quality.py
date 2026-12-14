"""Check brief checks, Quality, and the training reward on synthetic designs and flights."""

import copy
import itertools
from typing import Any

import pytest

from openrocket_env.briefs.load import get_brief
from openrocket_env.checks import check_design
from openrocket_env.design.inspect import DesignFacts, PayloadFit
from openrocket_env.design.parse import DesignSummary, MotorUse
from openrocket_env.flight.measure import BranchMetrics, Event, FlightMetrics
from openrocket_env.quality import closeness, reward_closeness, score, training_reward

ARC = get_brief("arc-2027")
DESIGN: dict[str, Any] = {
    "rocket": {
        "type": "rocket",
        "children": [{"type": "stage", "children": [{"type": "body_tube", "children": [{"type": "parachute"}]}]}],
    }
}


def _summary(**changes: Any) -> DesignSummary:
    """Describe a legal ARC design as the validator would.

    Args:
        **changes: Fields to override.

    Returns:
        The summary.
    """
    motor = MotorUse(
        "rocket.children[0].children[0].motor_mount",
        "AeroTech",
        "F42T/L",
        "d",
        1,
        52.0,
        "F",
        0.029,
        "automatic",
        0,
        False,
    )
    summary = DesignSummary(
        axial_stages=1, motors=[motor], recovery_paths=["rocket.children[0].children[0].children[0]"]
    )
    for key, value in changes.items():
        setattr(summary, key, value)
    return summary


def _facts(**changes: Any) -> DesignFacts:
    """Describe a legal ARC airframe.

    Args:
        **changes: Fields to override.

    Returns:
        The facts.
    """
    payload = PayloadFit("p", 0.118, 0.05, 0.12, "body_tube", 0.064, 0.3, True)
    facts = DesignFacts(0.8, 0.066, [(0.066, 0.35), (0.041, 0.3)], [payload], 0.0, {0: 1}, 1)
    for key, value in changes.items():
        setattr(facts, key, value)
    return facts


def _flight(condition: str, apogee: float, **changes: Any) -> FlightMetrics:
    """Describe a safe flight.

    Args:
        condition: Condition ID.
        apogee: Apogee in metres.
        **changes: Fields to override.

    Returns:
        The flight measurements.
    """
    branch = BranchMetrics(
        "Sustainer", True, apogee, 4.0, 2.0, 30.0, 50.0, [Event("RECOVERY_DEVICE_DEPLOYMENT", 8.0, apogee - 2, "Chute")]
    )
    flight = FlightMetrics(
        condition,
        "completed",
        apogee_m=apogee,
        liftoff_mass_kg=0.6,
        rail_exit_speed_mps=15.0,
        thrust_to_weight=7.0,
        max_mach=0.3,
        stability_min_cal=1.8,
        branches=[branch],
    )
    for key, value in changes.items():
        setattr(flight, key, value)
    return flight


FLIGHTS = [_flight("wind-2", 245.0), _flight("wind-5", 240.0), _flight("wind-8", 236.0)]


def _failed(
    brief: dict[str, Any], summary: DesignSummary, facts: DesignFacts, flights: list[FlightMetrics]
) -> set[str]:
    """List the IDs of failed checks.

    Args:
        brief: Brief.
        summary: Validator summary.
        facts: Design facts.
        flights: Flights.

    Returns:
        Failed check IDs.
    """
    return {c.check_id for c in check_design(brief, DESIGN, summary, facts, flights) if not c.passed}


def test_a_legal_safe_design_passes_every_check() -> None:
    """Pass every ARC check and score the mean closeness."""
    checks = check_design(ARC, DESIGN, _summary(), _facts(), FLIGHTS)
    assert [c.check_id for c in checks if not c.passed] == []
    result = score(ARC, checks, FLIGHTS, None)
    assert result["quality"] == pytest.approx(sum(closeness(ARC, f.apogee_m, 243.84) for f in FLIGHTS) / 3)
    assert result["reward_closeness"] == pytest.approx(result["quality"])
    assert training_reward(checks, result["reward_closeness"]) == pytest.approx(0.3 + 0.7 * result["quality"])


@pytest.mark.parametrize(
    ("summary", "facts", "flights", "failed"),
    [
        (
            _summary(motors=[MotorUse("m", "AeroTech", "G80T", "d", 1, 120.0, "G", 0.029, "automatic", 0, False)]),
            _facts(),
            FLIGHTS,
            {"motor_class", "total_impulse", "motor_allowed"},
        ),
        (_summary(), _facts(length_m=0.6), FLIGHTS, {"length_min"}),
        (_summary(), _facts(body_tubes=[(0.066, 0.35), (0.06, 0.3)]), FLIGHTS, {"two_diameters"}),
        (_summary(), _facts(payloads=[]), FLIGHTS, {"payload_mass", "payload_enclosed", "payload_container_diameter"}),
        (_summary(axial_stages=2), _facts(), FLIGHTS, {"stage_count", "ground_ignition"}),
        (_summary(), _facts(), [_flight("wind-2", 245.0, liftoff_mass_kg=0.7), *FLIGHTS[1:]], {"liftoff_mass"}),
        (_summary(), _facts(), [_flight("wind-2", 245.0, stability_min_cal=0.8), *FLIGHTS[1:]], {"stability_min"}),
        (_summary(), _facts(), [_flight("wind-2", 245.0, status="aborted"), *FLIGHTS[1:]], {"flight_completed"}),
    ],
)
def test_each_breach_fails_its_check(
    summary: DesignSummary, facts: DesignFacts, flights: list[FlightMetrics], failed: set[str]
) -> None:
    """Fail exactly the checks a breach touches, and score zero."""
    assert _failed(ARC, summary, facts, flights) == failed
    checks = check_design(ARC, DESIGN, summary, facts, flights)
    assert score(ARC, checks, flights, None)["quality"] == 0.0


def test_container_rules_measure_the_holding_part() -> None:
    """Size the container by the bore holding the payload, not by the payload's own packed size."""
    small_payload_wide_bore = PayloadFit("p", 0.118, 0.03, 0.05, "body_tube", 0.064, 0.3, True)
    assert "payload_container_diameter" not in _failed(
        ARC, _summary(), _facts(payloads=[small_payload_wide_bore]), FLIGHTS
    )
    narrow_bore = PayloadFit("p", 0.118, 0.04, 0.12, "body_tube", 0.04, 0.3, True)
    assert "payload_container_diameter" in _failed(ARC, _summary(), _facts(payloads=[narrow_bore]), FLIGHTS)


def test_landing_speed_counts_every_branch() -> None:
    """Fail when any separated part lands too fast."""
    fast = BranchMetrics("Booster", True, 100.0, 9.0, 5.0, 10.0, 20.0, [])
    flight = _flight("wind-2", 245.0)
    flight.branches.append(fast)
    assert "landing_speed" in _failed(ARC, _summary(), _facts(), [flight, *FLIGHTS[1:]])


def test_declared_objectives_score_against_the_declaration() -> None:
    """Require a declaration inside the window and score against it."""
    nasa = get_brief("nasa-sl-2027-college")
    assert closeness(nasa, 1500.0, 1500.0) == 1.0
    assert score(nasa, [], [_flight("a", 1450.0)], 1500.0)["target_m"] == 1500.0
    assert score(nasa, [], [_flight("a", 1450.0)], None)["quality"] == 0.0


def test_band_objectives_score_zero_outside_the_band() -> None:
    """Score zero outside Tulsa's valid band, however close to the target."""
    tulsa = get_brief("tulsa-one-mile")
    assert closeness(tulsa, tulsa["objective"]["max_m"] + 1, tulsa["objective"]["target_m"]) == 0.0
    assert closeness(tulsa, tulsa["objective"]["target_m"], tulsa["objective"]["target_m"]) == 1.0


def test_closeness_falls_linearly_to_zero_at_thirty_percent() -> None:
    """Give 1 on target, 0.5 at 15% off, and 0 at 30% off or more."""
    assert closeness(ARC, 243.84, 243.84) == 1.0
    assert closeness(ARC, 243.84 * 1.15, 243.84) == pytest.approx(0.5)
    assert closeness(ARC, 243.84 * 0.6, 243.84) == 0.0


def test_reward_closeness_adds_a_tail_beyond_a_24_percent_miss() -> None:
    """Match Quality's closeness up to a 24% miss, then fall gently to 0 at a 100% miss."""
    target = 243.84
    for factor in (1.0, 0.95, 1.1, 0.76, 1.24):
        assert reward_closeness(ARC, target * factor, target) == pytest.approx(closeness(ARC, target * factor, target))
    assert reward_closeness(ARC, target * 1.24, target) == pytest.approx(0.2)
    assert reward_closeness(ARC, target * 1.5, target) == pytest.approx(0.5 / 3.8)
    assert reward_closeness(ARC, target * 0.5, target) == pytest.approx(0.5 / 3.8)
    assert reward_closeness(ARC, 0.0, target) == pytest.approx(0.0, abs=1e-12)
    assert reward_closeness(ARC, target * 2, target) == pytest.approx(0.0, abs=1e-12)
    assert reward_closeness(ARC, target * 3, target) == 0.0
    sweep = [reward_closeness(ARC, target * (1 + step / 100), target) for step in range(101)]
    assert all(near > far for near, far in itertools.pairwise(sweep))


def test_reward_closeness_keeps_zero_outside_a_band_and_without_a_flight() -> None:
    """Give the tail no say where Quality has no flight to score or the brief voids the flight."""
    tulsa = get_brief("tulsa-one-mile")
    assert reward_closeness(tulsa, tulsa["objective"]["max_m"] + 1, tulsa["objective"]["target_m"]) == 0.0
    assert reward_closeness(ARC, None, 243.84) == 0.0
    assert reward_closeness(ARC, 243.84, None) == 0.0


def test_a_safe_design_far_from_target_still_earns_more_for_flying_closer() -> None:
    """Order two safe designs that Quality ties at 0, and keep both above the unsafe rungs."""
    safe = check_design(ARC, DESIGN, _summary(), _facts(), FLIGHTS)
    far = score(ARC, [], [_flight("a", 243.84 * 0.5)], None)
    farther = score(ARC, [], [_flight("a", 243.84 * 0.2)], None)
    assert far["quality"] == farther["quality"] == 0.0
    assert far["reward_closeness"] > farther["reward_closeness"] > 0.0
    rewards = [training_reward(safe, record["reward_closeness"]) for record in (far, farther)]
    assert rewards[0] > rewards[1] > 0.3


def test_benchmark_defaults_are_marked() -> None:
    """Mark limits that come from benchmark defaults rather than the rule book."""
    brief = copy.deepcopy(ARC)
    checks = check_design(brief, DESIGN, _summary(), _facts(), FLIGHTS)
    stability = next(c for c in checks if c.check_id == "stability_min")
    assert stability.source == (
        "benchmark_default" if any(p.startswith("safety.stability") for p in brief["benchmark_defaults"]) else "rule"
    )


def test_training_reward_orders_illegal_below_unsafe_below_safe() -> None:
    """Rank any safe design above any unsafe one, and any unsafe one above any illegal one."""
    illegal = check_design(ARC, DESIGN, _summary(axial_stages=2), _facts(), FLIGHTS)
    unsafe = check_design(
        ARC, DESIGN, _summary(), _facts(), [_flight("wind-2", 245.0, stability_min_cal=0.5), *FLIGHTS[1:]]
    )
    safe = check_design(ARC, DESIGN, _summary(), _facts(), FLIGHTS)
    assert training_reward(illegal, 0.0) <= 0.1 < training_reward(unsafe, 0.0) <= 0.3 <= training_reward(safe, 0.0)
