"""Check the training-brief generator: valid, deterministic, decontaminated, and scored-only missions."""

import copy
import json
from random import Random

import pytest

from openrocket_env.briefs.generate import (
    mission_problems,
    round_target,
    sample_brief,
    set_target,
    target_from_probes,
    too_close,
)
from openrocket_env.briefs.load import get_brief, list_briefs
from openrocket_env.briefs.render import render_prompt
from openrocket_env.briefs.schema import validate_brief
from openrocket_env.constants.briefs import FEET_TO_M
from openrocket_env.constants.generate import ARCHETYPES, GENERATED_TIER, TARGET_RANGE_M
from openrocket_env.design.catalog import matching_curves

TIER1 = list_briefs()
SAMPLE = [sample_brief(7, i) for i in range(200)]


def test_generated_briefs_are_valid_and_render() -> None:
    """Pass the brief format and render a prompt with the brief's ID."""
    for brief in SAMPLE:
        assert validate_brief(brief) == [], brief["brief_id"]
        assert brief["tier"] == GENERATED_TIER
        assert brief["brief_id"].startswith("gen-")
        assert brief["brief_id"] in render_prompt(brief)


def test_generation_is_deterministic() -> None:
    """Give the same bytes for the same seed and index, and different briefs for different seeds."""
    assert json.dumps(sample_brief(7, 3)) == json.dumps(SAMPLE[3])
    assert sample_brief(8, 3) != SAMPLE[3]


def test_every_archetype_and_objective_kind_appears() -> None:
    """Cover all four families and all four objective kinds in a modest sample."""
    assert {b["family"] for b in SAMPLE} == {spec[0] for spec in ARCHETYPES.values()}
    assert {b["objective"]["kind"] for b in SAMPLE} == {"point", "band", "declared", "drawn"}


def test_every_listed_motor_can_be_flown() -> None:
    """Name only motors OpenRocket 24.12 has with at least one ejection delay a design can ask for."""
    for brief in SAMPLE:
        for motor in brief["motors"].get("allowed", []):
            curves = matching_curves(motor["manufacturer"], motor["designation"])
            assert any(curve["delays"] for _, curve in curves), motor


def test_missions_state_only_scored_requirements() -> None:
    """Keep flight time, egg survival and penalties out of every template mission."""
    for brief in SAMPLE:
        assert mission_problems(brief, brief["mission"]) == [], brief["brief_id"]


@pytest.mark.parametrize(
    ("mission", "problem"),
    [
        ("Fly to 800 ft with a flight of 37 to 40 seconds.", "unscored requirement"),
        ("Bring the eggs back uncracked from 800 ft.", "unscored requirement"),
        ("Fly two eggs to 812 ft.", "number the brief does not"),
        ("", "empty"),
        ("Carry two raw eggs and bring every part down under parachute.", "altitude goal"),
    ],
)
def test_mission_checker_refuses_changed_or_unscored_text(mission: str, problem: str) -> None:
    """Refuse a mission that adds an unscored requirement or a number the brief does not state."""
    brief = copy.deepcopy(get_brief("arc-2027"))
    brief["not_modelled"] = []
    assert any(problem in p for p in mission_problems(brief, mission))


def test_decontamination_catches_a_near_copy_of_a_tier1_brief() -> None:
    """Drop a brief that is a tier 1 brief with its target moved by 5%."""
    near = copy.deepcopy(get_brief("arc-2027"))
    near["objective"]["target_m"] *= 1.05
    assert too_close(near, TIER1) == "arc-2027"
    far = copy.deepcopy(near)
    far["objective"]["target_m"] *= 1.3
    assert too_close(far, TIER1) is None


def test_probe_target_is_reachable_and_inside_the_archetype_range() -> None:
    """Pick a target below a legal probe's apogee and inside the archetype's range, or none."""
    brief = next(b for b in SAMPLE if b["family"] == "club")
    low, high = TARGET_RANGE_M["club"]
    rng = Random(1)
    for _ in range(20):
        target = target_from_probes(brief, [1000.0], rng)
        assert target is not None
        assert low <= target / 1.01
        assert target * 0.99 <= high
        assert target <= 0.95 * 1000.0 + 25 * FEET_TO_M
    assert target_from_probes(brief, [low * 0.5], rng) is None
    assert target_from_probes(brief, [], rng) is None


def test_set_target_keeps_each_objective_kind_valid() -> None:
    """Rewrite point, band, declared and drawn objectives around a new target."""
    for kind in ("point", "band", "declared", "drawn"):
        brief = next(b for b in SAMPLE if b["objective"]["kind"] == kind)
        moved = set_target(brief, round_target(321.0, brief["units_shown"]), Random(0))
        assert validate_brief(moved) == [], kind
        assert moved["objective"]["kind"] == kind
        assert mission_problems(moved, moved["mission"]) == []


def test_mission_checker_refuses_a_payload_the_brief_does_not_have() -> None:
    """Refuse "no payload is carried": the brief sets no payload rule either way."""
    brief = next(b for b in SAMPLE if b["payload"] is None and b["objective"]["kind"] == "point")
    mission = brief["mission"] + " No payload is carried."
    assert mission_problems(brief, mission) == ["mentions a payload, which the brief does not"]
