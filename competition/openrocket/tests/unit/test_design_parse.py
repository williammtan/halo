"""Check design validation without OpenRocket: valid designs pass and every rule refuses its breach."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from openrocket_env.design.catalog import preset_nodes
from openrocket_env.design.parse import SubmissionError, parse_submission, validate_design

DATA = Path(__file__).resolve().parents[1] / "data"
ALL = frozenset({"overrides", "custom_materials", "manual_drag", "reference_length", "custom_delays"})
C6 = {"manufacturer": "Estes", "designation": "C6", "digest": "c8743ef3fa99e14a89885cbe0ead47b2"}


def _rocket(children: list[dict[str, Any]], **top: Any) -> dict[str, Any]:
    """Wrap airframe sections in one stage.

    Args:
        children: Stage children.
        **top: Extra top-level fields.

    Returns:
        A submission.
    """
    return {"rocket": {"type": "rocket", "children": [{"type": "stage", "children": children}]}, **top}


def _tube(*children: dict[str, Any], **fields: Any) -> dict[str, Any]:
    """Build a body tube node.

    Args:
        *children: Tube children.
        **fields: Tube fields.

    Returns:
        The node.
    """
    return {"type": "body_tube", "length_m": 0.3, "outer_diameter_m": 0.04, **fields, "children": list(children)}


def test_kitchen_sink_is_valid_with_permissions() -> None:
    """Accept the design that uses every type and block, and count its motors."""
    design = json.loads((DATA / "kitchen_sink.json").read_text())
    issues, summary = validate_design(design, ALL)
    assert issues == []
    assert summary.axial_stages == 2
    assert sorted((m.designation, m.copies) for m in summary.motors) == [("A8", 2), ("C6", 1), ("C6", 3)]


def test_kitchen_sink_needs_its_permissions() -> None:
    """Refuse overrides, custom materials, manual drag, and reference length without permission."""
    issues, _ = validate_design(json.loads((DATA / "kitchen_sink.json").read_text()))
    assert len(issues) == 5
    assert all("permission" in issue for issue in issues)


@pytest.mark.parametrize(
    ("design", "fragment"),
    [
        (_rocket([{"type": "nose_cone", "shape": "conical", "shape_parameter": 0.5}]), "needs shape set"),
        (_rocket([{"type": "nose_cone", "shape": "haack", "shape_parameter": 0.5}]), "haack accepts"),
        (_rocket([{"type": "transition", "shape": "ogive", "clipped": True}]), "can be clipped"),
        (_rocket([_tube({"type": "trapezoidal_fin_set", "tab_length_m": 0.02})]), "need tab_height_m"),
        (_rocket([_tube({"type": "launch_lug", "angle": {"method": "fixed"}})]), 'only supports "relative"'),
        (_rocket([_tube({"type": "mass_component", "mass_kg": 0.1, "density_kg_m3": 100})]), "set only one of"),
        (_rocket([{"type": "trapezoidal_fin_set"}]), "cannot go inside stage"),
        (_rocket([_tube({"type": "bulkhead", "mass_override": 3})]), "is not a field of bulkhead"),
        (_rocket([_tube({"type": "bulkhead", "material": "Unobtainium"})]), "unknown bulk material"),
        (_rocket([{"type": "nose_cone", "shape": "pointy"}]), "must be one of"),
        (
            _rocket([_tube(motor_mount={"motor": {"manufacturer": "Estes", "designation": "Z99"}})]),
            "no motor Estes Z99",
        ),
        (_rocket([_tube(motor_mount={"motor": {"manufacturer": "Estes", "designation": "C6"}})]), "digest"),
        (_rocket([_tube(motor_mount={"motor": C6, "ejection_delay_s": 4})]), "sold with delays"),
        (_rocket([_tube(motor_mount={"motor": C6, "ejection_delay_s": "plugged"})]), "not sold plugged"),
        (_rocket([_tube({"type": "launch_lug", "preset": "preset-9999"})]), "unknown Parts Library preset"),
        (_rocket([_tube({"type": "launch_lug", "preset": "preset-2545"})]), "takes LAUNCH_LUG presets"),
        (_rocket([_tube({"type": "trapezoidal_fin_set", "fin_count": 9})]), "at most 8"),
        (_rocket([_tube({"type": "trapezoidal_fin_set", "cant_angle_deg": 20})]), "at most 15"),
        (_rocket([_tube(wall_thickness_m=-0.001)]), "must be above 0"),
        (_rocket([_tube({"type": "parachute", "deploy": {"event": "altitude"}})]), "altitude_m: required"),
        (_rocket([_tube({"type": "freeform_fin_set", "points": [[0, 0], [0.02, 0.01]]})]), "3 to 32"),
        (
            _rocket(
                [
                    _tube(
                        {
                            "type": "rail_button",
                            "total_height_m": 0.001,
                            "base_height_m": 0.002,
                            "flange_height_m": 0.002,
                        }
                    )
                ]
            ),
            "at least base_height_m",
        ),
        (_rocket([_tube()], extra=1), "unknown top-level key"),
        (_rocket([_tube()], declared_target_m=-5), "positive number"),
        ({"rocket": {"type": "rocket", "children": []}}, "needs at least one stage"),
    ],
)
def test_each_rule_refuses_its_breach(design: dict[str, Any], fragment: str) -> None:
    """Report each breach with its JSON path before anything is built."""
    issues, _ = validate_design(design)
    assert any(fragment in issue for issue in issues), issues


def test_custom_delay_needs_permission() -> None:
    """Accept an unsold delay only when the brief allows custom delays."""
    design = _rocket([_tube(motor_mount={"motor": C6, "ejection_delay_s": 4})])
    assert validate_design(design)[0]
    assert validate_design(design, frozenset({"custom_delays"}))[0] == []


def test_motor_copies_multiply_through_clusters_and_pods() -> None:
    """Count every flying copy of a motor: cluster size times pod or booster instances."""
    pods = {
        "type": "pod_set",
        "instances": {"count": 3},
        "children": [
            _tube(
                {
                    "type": "inner_tube",
                    "length_m": 0.07,
                    "outer_diameter_m": 0.019,
                    "cluster": "3-ring",
                    "motor_mount": {"motor": C6, "ejection_delay_s": 5},
                }
            )
        ],
    }
    _, summary = validate_design(_rocket([_tube(pods)]))
    assert [m.copies for m in summary.motors] == [9]


def test_every_published_preset_node_validates() -> None:
    """Make every node the catalog serves valid inside a fitting parent."""
    parents = {"nose_cone": "stage", "transition": "stage", "body_tube": "stage"}
    for kind, nodes in preset_nodes().items():
        for node in nodes.values():
            child = copy.deepcopy(node)
            design = _rocket([child]) if parents.get(kind) == "stage" else _rocket([_tube(child)])
            if kind in (
                "bulkhead",
                "centering_ring",
                "engine_block",
                "tube_coupler",
                "parachute",
                "streamer",
                "inner_tube",
            ):
                design = _rocket([_tube(child)])
            issues, _ = validate_design(design)
            assert issues == [], (kind, node.get("preset"), issues)


@pytest.mark.parametrize("raw", ["", "[1]", '{"rocket": 1, "rocket": 2}', b"\xff", "x" * 40_000])
def test_unreadable_submissions_are_refused(raw: str | bytes) -> None:
    """Refuse empty, non-object, duplicate-key, non-UTF-8, and oversize input."""
    with pytest.raises(SubmissionError):
        parse_submission(raw)
