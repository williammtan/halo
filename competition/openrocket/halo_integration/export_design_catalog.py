"""Export the motor list, materials, field defaults, and preset nodes from the pinned OpenRocket app."""

import json
import math
import os
from argparse import ArgumentParser
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from openrocket_env.constants.briefs import IMPULSE_CLASS_MAX_NS
from openrocket_env.constants.design import (
    ANGLE_METHODS,
    AXIAL_FROM,
    CLUSTER_LAYOUTS,
    PRESET_NODES_MEMBER,
    RADIAL_FROM,
)
from openrocket_env.constants.native_presets import OPENROCKET_PARTS_LIBRARY_SHA256, OPENROCKET_PRESETS
from openrocket_env.constants.simulation import DEFAULT_APP, ENGINE_VERSION
from openrocket_env.design.build import java_class, read_node
from openrocket_env.design.parse import validate_design
from openrocket_env.design.schema import BLOCK_DOCS, TYPES, UNITS
from openrocket_env.simulator import open_worker


def impulse_class(common_name: str, total_impulse_ns: float) -> str:
    """Name a motor's certified class from its common name, or from its impulse as a fallback.

    Args:
        common_name: Name such as "C6" or "1/2A3".
        total_impulse_ns: Largest total impulse of its thrust curves.

    Returns:
        The class letter.
    """
    letters = common_name.split("/")[-1].lstrip("0123456789")[:1].upper()
    if letters in IMPULSE_CLASS_MAX_NS:
        return letters
    for letter, upper in IMPULSE_CLASS_MAX_NS.items():
        if total_impulse_ns <= upper:
            return letter
    return "O+"


def _number(value: Any) -> float | None:
    """Convert a Java number to a finite float, or None.

    Args:
        value: Java or Python number.

    Returns:
        The float, or None when it is not finite.
    """
    number = float(value)
    return number if math.isfinite(number) else None


def export_motors(core: Any) -> dict[str, Any]:
    """Read every motor set and thrust curve in OpenRocket's database.

    Args:
        core: Active OpenRocket Java package.

    Returns:
        The versioned motor list.
    """
    motors = []
    for motor_set in core.startup.Application.getMotorSetDatabase().getMotorSets():
        curves: list[dict[str, Any]] = []
        for curve in motor_set.getMotors():
            delays = [float(d) for d in curve.getStandardDelays()]
            curves.append(
                {
                    "digest": str(curve.getDigest()),
                    "delays": ["plugged" if math.isinf(d) else d for d in delays],
                    "total_impulse_ns": _number(curve.getTotalImpulseEstimate()),
                    "average_thrust_n": _number(curve.getAverageThrustEstimate()),
                    "max_thrust_n": _number(curve.getMaxThrustEstimate()),
                    "burn_time_s": _number(curve.getBurnTimeEstimate()),
                    "launch_mass_kg": _number(curve.getLaunchMass()),
                    "burnout_mass_kg": _number(curve.getBurnoutMass()),
                    "case_info": str(curve.getCaseInfo() or ""),
                    "description": str(curve.getDescription() or ""),
                }
            )
        impulse = max((float(c["total_impulse_ns"] or 0.0) for c in curves), default=0.0)
        motors.append(
            {
                "manufacturer": str(motor_set.getManufacturer().getSimpleName()),
                "designation": str(motor_set.getDesignation()),
                "common_name": str(motor_set.getCommonName()),
                "type": str(motor_set.getType()),
                "diameter_m": float(motor_set.getDiameter()),
                "length_m": float(motor_set.getLength()),
                "impulse_class": impulse_class(str(motor_set.getCommonName()), impulse),
                "curves": curves,
            }
        )
    motors.sort(key=lambda m: (m["manufacturer"], m["designation"]))
    return {"openrocket_version": ENGINE_VERSION, "motors": motors}


def export_materials(core: Any) -> dict[str, Any]:
    """Read OpenRocket's bulk, surface, and line material lists.

    Args:
        core: Active OpenRocket Java package.

    Returns:
        The versioned material lists with densities.
    """
    databases = core.database.Databases
    lists = {}
    for kind in ("bulk", "surface", "line"):
        lists[kind] = [
            {"name": str(m.getName()), "density": float(m.getDensity())}
            for m in getattr(databases, f"{kind.upper()}_MATERIAL")
        ]
    return {
        "openrocket_version": ENGINE_VERSION,
        "units": {"bulk": "kg/m3", "surface": "kg/m2", "line": "kg/m"},
        **lists,
        "preset_materials": export_preset_materials(core),
    }


def _labels(core: Any, dotted: str) -> list[dict[str, str]]:
    """List an enum's JSON values with OpenRocket's own labels.

    Args:
        core: Active OpenRocket Java package.
        dotted: Enum class path.

    Returns:
        Value and label pairs.
    """
    return [{"value": str(c.name()).lower(), "label": str(c)} for c in java_class(core, dotted).values()]


def export_component_fields(core: Any, material_table: dict[str, Any]) -> dict[str, Any]:
    """Describe every component type with fresh-component defaults and value labels.

    Args:
        core: Active OpenRocket Java package.
        material_table: The material export, used to name default materials.

    Returns:
        The versioned field catalog.
    """
    components = {}
    for kind, spec in TYPES.items():
        fresh = getattr(core.rocketcomponent, spec.java)()
        defaults = read_node(fresh, kind, material_table)
        fields = {}
        for name, field_spec in spec.fields.items():
            entry: dict[str, Any] = {
                "kind": field_spec.kind,
                "unit": field_spec.unit or UNITS.get(field_spec.kind, ""),
                "doc": field_spec.doc,
            }
            if field_spec.low is not None:
                entry["minimum"] = field_spec.low
                entry["minimum_inclusive"] = field_spec.low_inclusive
            if field_spec.high is not None:
                entry["maximum"] = field_spec.high
            if field_spec.auto:
                entry["accepts_auto"] = True
            if field_spec.gated:
                entry["needs_permission"] = field_spec.gated
            if field_spec.java_enum:
                labels = {item["value"]: item["label"] for item in _labels(core, field_spec.java_enum)}
                entry["choices"] = [{"value": v, "label": labels.get(v, v)} for v in field_spec.choices]
            if name in defaults:
                entry["default"] = defaults[name]
            fields[name] = entry
        components[kind] = {
            "doc": spec.doc,
            "openrocket_class": spec.java,
            "preset_type": spec.preset_type,
            "children": list(spec.children),
            "blocks": sorted(spec.blocks),
            "fields": fields,
        }
    rc = "rocketcomponent"
    block_values = {
        "position.from": [
            {"value": k, "label": str(getattr(java_class(core, f"{rc}.position.AxialMethod"), v))}
            for k, v in AXIAL_FROM.items()
        ],
        "radial.from": [
            {"value": k, "label": str(getattr(java_class(core, f"{rc}.position.RadiusMethod"), v))}
            for k, v in RADIAL_FROM.items()
        ],
        "angle.method": [
            {"value": k, "label": str(getattr(java_class(core, f"{rc}.position.AngleMethod"), v))}
            for k, v in ANGLE_METHODS.items()
        ],
        "deploy.event": _labels(core, f"{rc}.DeploymentConfiguration$DeployEvent"),
        "separation.event": _labels(core, f"{rc}.StageSeparationConfiguration$SeparationEvent"),
        "motor_mount.ignition.event": _labels(core, "motor.IgnitionEvent"),
        "cluster": [{"value": layout, "label": layout} for layout in CLUSTER_LAYOUTS],
    }
    return {
        "openrocket_version": ENGINE_VERSION,
        "components": components,
        "blocks": BLOCK_DOCS,
        "block_values": block_values,
    }


def export_preset_materials(core: Any) -> dict[str, list[dict[str, Any]]]:
    """List the materials that ship with Parts Library presets but are not in OpenRocket's lists.

    A preset material keeps OpenRocket's name when that name is unambiguous. When presets use one
    name with several densities, or reuse a listed name with another density, the JSON name adds
    the density in brackets so every name selects exactly one material.

    Args:
        core: Active OpenRocket Java package.

    Returns:
        Materials by kind, each with its JSON name, OpenRocket name, and density.
    """
    databases = core.database.Databases
    listed = {
        kind: {str(m.getName()): float(m.getDensity()) for m in getattr(databases, f"{kind.upper()}_MATERIAL")}
        for kind in ("bulk", "surface", "line")
    }
    units = {"bulk": "kg/m3", "surface": "kg/m2", "line": "kg/m"}
    found: dict[str, dict[str, set[float]]] = {"bulk": {}, "surface": {}, "line": {}}
    for preset in core.startup.Application.getComponentPresetDao().listAll():
        for key in (core.preset.ComponentPreset.MATERIAL, core.preset.ComponentPreset.LINE_MATERIAL):
            if not preset.has(key):
                continue
            material = preset.get(key)
            kind = str(material.getType().name()).lower()
            name, density = str(material.getName()), float(material.getDensity())
            if kind not in found or (name in listed[kind] and math.isclose(listed[kind][name], density)):
                continue
            found[kind].setdefault(name, set()).add(density)
    result: dict[str, list[dict[str, Any]]] = {}
    for kind, names in found.items():
        rows = []
        for name, densities in sorted(names.items()):
            ambiguous = len(densities) > 1 or name in listed[kind]
            for density in sorted(densities):
                json_name = f"{name} [{density:g} {units[kind]}]" if ambiguous else name
                rows.append({"name": json_name, "openrocket_name": name, "density": density})
        result[kind] = rows
    return result


def export_preset_nodes(core: Any, material_table: dict[str, Any]) -> dict[str, Any]:
    """Load every preset into each component type that accepts it and read it back as a node.

    Args:
        core: Active OpenRocket Java package.
        material_table: The material export, used to name preset materials.

    Returns:
        Nodes keyed by component type and then preset ID.

    Raises:
        RuntimeError: OpenRocket lacks a preset recorded in the Parts Library export.
    """
    dao = core.startup.Application.getComponentPresetDao()
    by_identity = {
        (str(p.getManufacturer().getSimpleName()), str(p.getPartNo()), str(p.getDigest())): p for p in dao.listAll()
    }
    nodes: dict[str, dict[str, Any]] = {}
    excluded: dict[str, dict[str, list[str]]] = {}
    for kind, spec in TYPES.items():
        if spec.preset_type is None:
            continue
        nodes[kind] = {}
        for preset_id, entry in OPENROCKET_PRESETS.items():
            if entry["type"] != spec.preset_type:
                continue
            preset = by_identity.get((entry["manufacturer"], entry["part_number"], entry["digest"]))
            if preset is None:
                raise RuntimeError(f"OpenRocket lacks {preset_id}.")
            component = getattr(core.rocketcomponent, spec.java)()
            component.loadPreset(preset)
            node = read_node(component, kind, material_table)
            node["preset"] = preset_id
            problems = _node_problems(kind, node)
            if problems:
                excluded.setdefault(kind, {})[preset_id] = problems
                continue
            nodes[kind][preset_id] = node
    return {
        "openrocket_version": ENGINE_VERSION,
        "parts_library_sha256": OPENROCKET_PARTS_LIBRARY_SHA256,
        "nodes": nodes,
        "excluded": excluded,
    }


def _node_problems(kind: str, node: dict[str, Any]) -> list[str]:
    """Validate a preset node in a minimal rocket, so the catalog serves only usable presets.

    Some Parts Library rows are inconsistent; for example preset-5179 lists an inner diameter larger
    than its outer diameter, which gives a negative wall thickness.

    Args:
        kind: Component type.
        node: Node read from the loaded preset.

    Returns:
        Validation problems, empty when the node is usable.
    """
    child = dict(node)
    if kind in ("nose_cone", "transition", "body_tube"):
        stage_children = [child]
    else:
        stage_children = [{"type": "body_tube", "children": [child]}]
    design = {"rocket": {"type": "rocket", "children": [{"type": "stage", "children": stage_children}]}}
    return [issue.split(": ", 1)[1] for issue in validate_design(design)[0]]


def main() -> None:
    """Write the four catalog files to a new output directory.

    Raises:
        FileExistsError: The output directory already exists.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--openrocket-app", type=Path, default=Path(os.environ.get("OPENROCKET_APP", DEFAULT_APP)))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with open_worker(args.openrocket_app) as helper:
        core = helper.openrocket_core
        if core is None:
            raise RuntimeError("Start the OpenRocket worker before exporting.")
        material_table = export_materials(core)
        for name, payload in (
            ("motors.json", export_motors(core)),
            ("materials.json", material_table),
            ("component-fields.json", export_component_fields(core, material_table)),
        ):
            (args.out / name).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        presets = export_preset_nodes(core, material_table)
    with ZipFile(args.out / "preset-nodes.zip", "x", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr(PRESET_NODES_MEMBER, json.dumps(presets, separators=(",", ":"), ensure_ascii=False))


if __name__ == "__main__":
    main()
