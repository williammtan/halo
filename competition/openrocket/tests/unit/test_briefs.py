"""Check the competition brief format, the 25 tier 1 briefs, and prompt rendering."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from openrocket_env.briefs.load import find_brief, get_brief, list_briefs
from openrocket_env.briefs.render import render_prompt
from openrocket_env.briefs.schema import validate_brief
from openrocket_env.constants.briefs import EXTRA_BRIEF_DIRS_ENV
from openrocket_env.design.catalog import matching_curves

TIER1_IDS = {
    "arc-2027",
    "ukroc-2027",
    "france-rocketry-challenge-2027",
    "koshien-2026-final",
    "koshien-2026-qualifier-b",
    "koshien-2026-qualifier-c",
    "nasa-sl-2027-college",
    "nasa-sl-2027-high-school",
    "irec-2027-10k-cots",
    "euroc-2026-3000m",
    "ukseds-2026-27",
    "launch-canada-2026-junior",
    "aurc-2026-5000ft",
    "aurc-2026-10000ft",
    "battle-of-the-rockets-target-altitude",
    "nzra-target-altitude",
    "tulsa-one-mile",
    "far-51025-5000ft",
    "far-51025-10000ft",
    "nxrs-2026",
    "us-precision-altitude-random",
    "us-precision-payload-150m",
    "us-precision-payload-egg-300m",
    "us-precision-payload-two-eggs-500m",
    "fai-s2p-precision-payload",
}


def test_all_25_tier1_briefs_load() -> None:
    """Load exactly the 25 planned briefs, each valid and with a citation."""
    briefs = list_briefs()
    assert {b["brief_id"] for b in briefs} == TIER1_IDS
    for brief in briefs:
        assert brief["source"]["url"].startswith("http")
        assert brief["tier"] == 1


@pytest.mark.parametrize("brief_id", sorted(TIER1_IDS))
def test_every_allowed_motor_exists_in_openrocket(brief_id: str) -> None:
    """Name only motors that OpenRocket 24.12's database contains."""
    for motor in get_brief(brief_id)["motors"].get("allowed", []):
        assert matching_curves(motor["manufacturer"], motor["designation"]), motor


@pytest.mark.parametrize("brief_id", sorted(TIER1_IDS))
def test_every_brief_renders_a_prompt(brief_id: str) -> None:
    """Render the brief ID, objective, limits, launch, scoring, and format guide."""
    prompt = render_prompt(get_brief(brief_id))
    assert brief_id in prompt
    for heading in ("Limits:", "Launch:", "Scoring:", '{"rocket"'):
        assert heading in prompt


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b: b.update(extra=1), "brief.extra: unknown field"),
        (lambda b: b["objective"].pop("target_m"), "objective.target_m: required"),
        (lambda b: b["launch"]["conditions"][0].pop("wind_speed_mps"), "exactly one of wind_speed_mps and wind_levels"),
        (lambda b: b["launch"].update(rod_direction_deg=10), "only used when into_wind is false"),
        (lambda b: b["launch"].update(temperature_k=300), "temperature_k and pressure_pa together"),
        (lambda b: b.update(permissions=["fly_anything"]), "permissions"),
        (lambda b: b.update(benchmark_defaults=["safety.nothing"]), "does not name a field"),
        (lambda b: b["safety"]["stability"].update(basis="degrees"), "safety.stability.basis"),
    ],
)
def test_invalid_briefs_are_refused(change: Callable[[dict[str, Any]], Any], message: str) -> None:
    """Report each kind of brief error with its path."""
    brief = copy.deepcopy(get_brief("arc-2027"))
    change(brief)
    assert any(message in error for error in validate_brief(brief)), validate_brief(brief)


def test_brief_json_round_trips() -> None:
    """Keep every brief serialisable as plain JSON."""
    for brief in list_briefs():
        assert json.loads(json.dumps(brief)) == brief


def test_prompt_marks_unscored_parts() -> None:
    """Say which parts of the mission are not scored."""
    prompt = render_prompt(get_brief("arc-2027"))
    assert "Outside this brief (described above but not checked or scored):" in prompt
    assert "Flight duration window of 37-40 s" in prompt


def test_find_brief_searches_extra_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Find tier 1 briefs, then briefs in OPENROCKET_EXTRA_BRIEF_DIRS, and nothing else."""
    extra = tmp_path / "train"
    extra.mkdir()
    brief = {**copy.deepcopy(get_brief("arc-2027")), "brief_id": "gen-test-0001", "tier": 3}
    (extra / "gen-test-0001.json").write_text(json.dumps(brief), encoding="utf-8")
    assert find_brief("arc-2027")["brief_id"] == "arc-2027"
    with pytest.raises(ValueError, match="Unknown brief"):
        find_brief("gen-test-0001")
    monkeypatch.setenv(EXTRA_BRIEF_DIRS_ENV, str(extra))
    assert find_brief("gen-test-0001")["tier"] == 3


def test_find_brief_refuses_a_brief_in_two_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse an ID that two directories hold, rather than pick one."""
    extra = tmp_path / "copy"
    extra.mkdir()
    (extra / "arc-2027.json").write_text(json.dumps(get_brief("arc-2027")), encoding="utf-8")
    monkeypatch.setenv(EXTRA_BRIEF_DIRS_ENV, str(extra))
    with pytest.raises(ValueError, match="more than one directory"):
        find_brief("arc-2027")


@pytest.mark.parametrize("brief_id", ["../tier1/arc-2027", "arc-2027/../arc-2027", "/etc/passwd", "", "ARC-2027"])
def test_brief_lookup_refuses_ids_that_are_not_slugs(brief_id: str) -> None:
    """Never build a path from an ID that could leave the brief directory."""
    for lookup in (get_brief, find_brief):
        with pytest.raises(ValueError, match="Unknown brief"):
            lookup(brief_id)
