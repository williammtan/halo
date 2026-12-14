"""Check the design JSON against the real OpenRocket 24.12 app: every field, value, setter, and preset."""

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from openrocket_env.constants.design import ANGLE_METHODS, AXIAL_FROM, CLUSTER_LAYOUTS, RADIAL_FROM
from openrocket_env.constants.native_presets import OPENROCKET_PRESETS
from openrocket_env.design.build import BuildError, build_design, kept, read_field, read_node, to_java
from openrocket_env.design.catalog import material_names, preset_nodes
from openrocket_env.design.coverage import EXCLUDED, HANDLED
from openrocket_env.design.parse import validate_design
from openrocket_env.design.schema import TYPES, Field
from openrocket_env.flight.simulate import fly_design

DATA = Path(__file__).resolve().parents[1] / "data"
ALL_PERMISSIONS = frozenset({"overrides", "custom_materials", "manual_drag", "reference_length", "custom_delays"})
CALM = {
    "launch": {
        "rod_length_m": 1.0,
        "rod_angle_deg": 0,
        "into_wind": True,
        "site_altitude_m": 0,
        "latitude_deg": 40,
        "conditions": [{"id": "wind-0", "wind_speed_mps": 0}, {"id": "wind-5", "wind_speed_mps": 5}],
    }
}
# Plausible values for fields that a generic value would break, and fields each one needs alongside.
SPECIAL: dict[str, Any] = {
    "shape_parameter": 0.5,
    "cluster_scale": 1.2,
    "mass_kg": 0.05,
    "density_kg_m3": 300.0,
    "cd": 0.9,
    "fin_count": 5,
    "line_count": 7,
    "cant_angle_deg": 2.0,
    "custom_reference_length_m": 0.05,
    "reference_type": "custom",
    "sweep_angle_deg": 20.0,
    "diameter_m": 0.4,
    "outer_diameter_m": 0.03,
    "inner_diameter_m": 0.02,
    "packed_diameter_m": 0.015,
    "total_height_m": 0.012,
    "base_height_m": 0.002,
    "flange_height_m": 0.002,
    "screw_height_m": 0.003,
    "radial_position_m": 0.003,
}
NEEDS: dict[str, dict[str, Any]] = {
    "custom_reference_length_m": {"reference_type": "custom"},
    "inner_diameter_m": {"outer_diameter_m": 0.035},
    "tab_length_m": {"tab_height_m": 0.005},
    "tab_offset_m": {"tab_height_m": 0.005, "tab_length_m": 0.03},
    "tab_offset_from": {"tab_height_m": 0.005, "tab_length_m": 0.03},
    "shape_parameter": {"shape": "power"},
    "clipped": {"shape": "ellipsoid"},
}
COMPONENT_CLASSES = {spec.java: kind for kind, spec in TYPES.items()}


@pytest.fixture
def helper(openrocket: Any) -> Any:
    """Use the session's OpenRocket worker.

    Args:
        openrocket: Session-wide worker from conftest.

    Returns:
        The OpenRocket helper.
    """
    return openrocket


def _value(spec: Field, name: str) -> Any:
    """Pick a plausible non-default value for one field.

    Args:
        spec: Registry entry.
        name: Field name.

    Returns:
        A JSON value.
    """
    if name in SPECIAL:
        return SPECIAL[name]
    if spec.kind in ("len", "dia"):
        return 0.001 if "thickness" in name else 0.02
    return {
        "ang": 7.0,
        "num": 0.37,
        "int": 3,
        "bool": True,
        "str": "Test text",
        "enum": spec.choices[1] if len(spec.choices) > 1 else spec.choices[0] if spec.choices else None,
        "mat_bulk": "Balsa",
        "mat_surface": "Mylar",
        "mat_line": "Kevlar 12-strand (3.2 mm, 1/8 in)",
    }[spec.kind]


def _wrap(kind: str, node: dict[str, Any]) -> dict[str, Any]:
    """Place one node in the smallest valid rocket.

    Args:
        kind: Component type.
        node: Node fields.

    Returns:
        A submission.
    """
    node = {"type": kind, "name": "UNDER_TEST", **node}
    tube = {"type": "body_tube", "name": "Host", "length_m": 0.3, "outer_diameter_m": 0.04}
    if kind == "rocket":
        return {"rocket": {**node, "children": [{"type": "stage", "children": [tube]}]}}
    if kind == "stage":
        return {"rocket": {"type": "rocket", "children": [{**node, "children": [tube]}]}}
    if kind in ("nose_cone", "transition", "body_tube"):
        return {"rocket": {"type": "rocket", "children": [{"type": "stage", "children": [tube, node]}]}}
    if kind in ("booster", "pod_set"):
        node.setdefault("children", [{"type": "body_tube", "length_m": 0.1, "outer_diameter_m": 0.02}])
    return {"rocket": {"type": "rocket", "children": [{"type": "stage", "children": [{**tube, "children": [node]}]}]}}


def _cases() -> Iterator[tuple[str, str, str]]:
    """List every field, plus "auto" for fields that accept it.

    Yields:
        Component type, field name, and "value" or "auto".
    """
    for kind, spec in TYPES.items():
        for name, field_spec in spec.fields.items():
            yield kind, name, "value"
            if field_spec.auto:
                yield kind, name, "auto"


@pytest.mark.parametrize(("kind", "name", "variant"), list(_cases()))
def test_every_field_survives_build_save_and_reopen(
    helper: Any, kind: str, name: str, variant: str, tmp_path: Path
) -> None:
    """Set each field alone, then read it back live and from a saved .ork."""
    spec = TYPES[kind].fields[name]
    value = "auto" if variant == "auto" else _value(spec, name)
    design = _wrap(kind, {**NEEDS.get(name, {}), name: value})
    issues, _ = validate_design(design, ALL_PERMISSIONS)
    assert not issues, issues
    built = build_design(helper.openrocket_core, design)
    target = (
        built.components["rocket"]
        if kind == "rocket"
        else next(
            c
            for p, c in built.components.items()
            if built.kinds[p] == kind and str(c.getName()) in ("UNDER_TEST", value)
        )
    )
    built.document.addSimulation(helper.openrocket_core.document.Simulation(built.document, built.rocket))
    helper.save_doc(tmp_path / "field.ork", built.document)
    reopened = helper.load_doc(tmp_path / "field.ork").getRocket()
    twin = (
        reopened
        if kind == "rocket"
        else helper.get_component_named(reopened, value if name == "name" else "UNDER_TEST")
    )
    for component in (target, twin):
        raw = read_field(component, spec, auto=variant == "auto")
        assert bool(raw) if variant == "auto" else kept(helper.openrocket_core, spec, value, raw)


def test_kitchen_sink_builds_flies_and_reopens(helper: Any, tmp_path: Path) -> None:
    """Build a design that uses every component type and block, fly it, and reopen the saved file."""
    design = json.loads((DATA / "kitchen_sink.json").read_text())
    issues, summary = validate_design(design, ALL_PERMISSIONS)
    assert not issues, issues
    result = fly_design(helper, design, CALM, summary.payload_paths, tmp_path / "sink.ork")
    assert not result.build_issues
    assert result.facts is not None
    assert result.facts.stage_count == 2
    for flight in result.flights:
        assert flight.status == "completed", flight.error
        assert len(flight.branches) == 3
        assert {"STAGE_SEPARATION", "RECOVERY_DEVICE_DEPLOYMENT", "GROUND_HIT"} <= {e.kind for e in flight.events} | {
            e.kind for b in flight.branches for e in b.deployments
        } | {"GROUND_HIT"}
    reopened = helper.load_doc(tmp_path / "sink.ork").getRocket()
    strap = helper.get_component_named(reopened, "Strap tube")
    config = reopened.getSelectedConfiguration().getFlightConfigurationID()
    assert str(strap.getMotorConfig(config).getMotor().getDigest()) == "f3a785e1523935caf239c7366cf81fee"
    assert str(helper.get_component_named(reopened, "Coupler").getMaterial().getName()) == "Test resin"


def test_every_value_list_entry_is_accepted(helper: Any) -> None:
    """Set every value of every value list and block word, and read it back."""
    core = helper.openrocket_core
    rc = core.rocketcomponent
    for kind, spec in TYPES.items():
        for name, field_spec in spec.fields.items():
            for choice in field_spec.choices:
                component = getattr(rc, spec.java)()
                getattr(component, field_spec.setter)(to_java(core, field_spec, choice))
                assert str(read_field(component, field_spec).name()).lower() == choice, (kind, name, choice)
    for word, constant in AXIAL_FROM.items():
        fin = rc.TrapezoidFinSet()
        fin.setAxialMethod(getattr(rc.position.AxialMethod, constant))
        assert str(fin.getAxialMethod().name()) == constant, word
    rocket, stage, tube = rc.Rocket(), rc.AxialStage(), rc.BodyTube()
    rocket.addChild(stage)
    stage.addChild(tube)
    for word, constant in RADIAL_FROM.items():
        pods = rc.PodSet()
        tube.addChild(pods)
        pods.setRadiusMethod(getattr(rc.position.RadiusMethod, constant))
        assert str(pods.getRadiusMethod().name()) == constant, word
    for word, constant in ANGLE_METHODS.items():
        fin = rc.TrapezoidFinSet()
        tube.addChild(fin)
        fin.setAngleMethod(getattr(rc.position.AngleMethod, constant))
        assert str(fin.getAngleMethod().name()) == constant, word
    layouts = {str(layout.getXMLName()) for layout in rc.ClusterConfiguration.CONFIGURATIONS}
    assert layouts == set(CLUSTER_LAYOUTS)


def test_every_public_setter_is_accounted_for(helper: Any) -> None:
    """Classify all public setters as a registry field, a block or brief setting, or an exclusion."""
    core = helper.openrocket_core
    extra = {
        "MotorConfiguration": core.motor.MotorConfiguration,
        "DeploymentConfiguration": core.rocketcomponent.DeploymentConfiguration,
        "StageSeparationConfiguration": core.rocketcomponent.StageSeparationConfiguration,
        "FlightConfiguration": core.rocketcomponent.FlightConfiguration,
        "SimulationOptions": core.simulation.SimulationOptions,
    }
    classes = {spec.java: getattr(core.rocketcomponent, spec.java) for spec in TYPES.values()} | extra
    unaccounted, total = [], 0
    for class_name, java in classes.items():
        mapped: set[str] = set()
        if class_name in COMPONENT_CLASSES:
            fields = TYPES[COMPONENT_CLASSES[class_name]].fields.values()
            mapped = {f.setter for f in fields} | {f.auto for f in fields if f.auto}
        for method in java.class_.getMethods():
            name = str(method.getName())
            if not name.startswith("set") or method.getParameterCount() < 1:
                continue
            total += 1
            params = ",".join(str(p.getSimpleName()) for p in method.getParameterTypes())
            keys = [name, f"{name}({class_name})", f"{class_name}.{name}", f"{name}({params})"]
            prefixed = [
                k for k in EXCLUDED if k.endswith(f"({class_name})") and "*" in k and name.startswith(k.split("*")[0])
            ]
            if name in mapped or prefixed or any(k in HANDLED or k in EXCLUDED for k in keys):
                continue
            unaccounted.append(f"{class_name}.{name}({params})")
    assert total > 800
    assert sorted(set(unaccounted)) == []


def test_every_preset_reads_back_as_its_published_node(helper: Any) -> None:
    """Load each Parts Library preset in OpenRocket and compare it with the node the catalog serves."""
    core = helper.openrocket_core
    dao = core.startup.Application.getComponentPresetDao()
    presets = {str(p.getDigest()): p for p in dao.listAll()}
    for kind, nodes in preset_nodes().items():
        java = TYPES[kind].java
        for preset_id, node in nodes.items():
            component = getattr(core.rocketcomponent, java)()
            component.loadPreset(presets[OPENROCKET_PRESETS[preset_id]["digest"]])
            assert read_node(component, kind) | {"preset": preset_id} == node, (kind, preset_id)


def test_flights_repeat_exactly_in_wind(helper: Any) -> None:
    """Fly one design twice in gusty wind and get identical flights."""
    design = json.loads((DATA / "kitchen_sink.json").read_text())
    _, summary = validate_design(design, ALL_PERMISSIONS)
    first = fly_design(helper, design, CALM, summary.payload_paths)
    second = fly_design(helper, design, CALM, summary.payload_paths)
    scored = (
        "apogee_m",
        "max_speed_mps",
        "liftoff_mass_kg",
        "rail_exit_speed_mps",
        "thrust_to_weight",
        "stability_min_cal",
    )
    for a, b in zip(first.flights, second.flights, strict=True):
        for attribute in scored:
            assert getattr(a, attribute) == pytest.approx(getattr(b, attribute), rel=1e-6), attribute
        # Tumbling separated stages can still differ by a few centimetres (see the spec, section 13).
        for branch_a, branch_b in zip(a.branches, b.branches, strict=True):
            assert branch_a.landed == branch_b.landed
            for attribute in ("apogee_m", "drift_m"):
                assert getattr(branch_a, attribute) == pytest.approx(getattr(branch_b, attribute), abs=0.2, rel=1e-2)
            assert branch_a.landing_speed_mps == pytest.approx(branch_b.landing_speed_mps, rel=1e-2)


def test_values_openrocket_would_change_are_refused(helper: Any) -> None:
    """Refuse a wall thicker than the tube's radius instead of flying a clamped design."""
    design = _wrap("body_tube", {"outer_diameter_m": 0.04, "wall_thickness_m": 0.05})
    assert not validate_design(design)[0]
    with pytest.raises(BuildError, match="changed"):
        build_design(helper.openrocket_core, design)


def test_a_density_given_before_the_packed_size_is_kept(helper: Any) -> None:
    """Keep a mass part's density whatever the key order: OpenRocket converts it with the volume at the time."""
    node = {"density_kg_m3": 32, "packed_length_m": 0.15, "packed_diameter_m": 0.03}
    build_design(helper.openrocket_core, _wrap("mass_component", node))


def test_a_ring_sized_to_the_motor_tube_keeps_its_hole_away_from_it(helper: Any) -> None:
    """Keep a centering ring's given inner diameter when it equals the motor tube's but sits off that tube.

    A new ring's inner diameter follows an overlapping inner tube automatically; setting the value it already has
    left that automation on, and the ring's hole then closed once it was placed away from the tube.
    """
    mount = {"type": "inner_tube", "name": "Mount", "length_m": 0.09, "outer_diameter_m": 0.0305}
    ring = {
        "type": "centering_ring",
        "name": "UNDER_TEST",
        "length_m": 0.003,
        "outer_diameter_m": 0.048,
        "inner_diameter_m": 0.0305,
        "position": {"from": "bottom", "offset_m": -0.15},
    }
    tube = {"type": "body_tube", "name": "Host", "length_m": 0.3, "outer_diameter_m": 0.05, "children": [mount, ring]}
    build_design(
        helper.openrocket_core, {"rocket": {"type": "rocket", "children": [{"type": "stage", "children": [tube]}]}}
    )


def test_angles_past_180_degrees_read_back_as_kept(helper: Any) -> None:
    """Accept 270° read back as -90°: OpenRocket wraps directions, and it is the same angle."""
    spec = TYPES["mass_component"].fields["radial_direction_deg"]
    assert kept(helper.openrocket_core, spec, 270, -math.pi / 2)
    assert not kept(helper.openrocket_core, spec, 270, math.pi / 2)


def test_material_lists_match_openrocket(helper: Any) -> None:
    """Serve exactly OpenRocket's listed materials, in addition to preset materials."""
    databases = helper.openrocket_core.database.Databases
    for kind in ("bulk", "surface", "line"):
        listed = {str(m.getName()) for m in getattr(databases, f"{kind.upper()}_MATERIAL")}
        assert listed <= set(material_names(kind))
