"""Answer read-only design catalog questions from the registry and the OpenRocket 24.12 exports."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from openrocket_env.briefs.load import find_brief
from openrocket_env.briefs.render import render_prompt
from openrocket_env.competition import precheck
from openrocket_env.constants.design import (
    CLUSTER_LAYOUTS,
    DESIGN_PAGE_SIZE,
    DIGEST_PREFIX_CHARS,
    MAX_COMPONENTS,
    MAX_DEPTH,
    MAX_DESIGN_CHARS,
    MAX_FREEFORM_POINTS,
    MAX_INSTANCES,
    MAX_STAGES,
    MOTOR_PAGE_SIZE,
    SHAPE_PARAMETER_RANGES,
    SUBMISSION_DIR_ENV,
)
from openrocket_env.constants.native_presets import OPENROCKET_PRESETS
from openrocket_env.design.catalog import component_fields, material_names, motors, preset_nodes
from openrocket_env.design.schema import ALTERNATIVES, BLOCK_DOCS, RELATIVE_ANGLE_ONLY, ROW_INSTANCED, TYPES

_SIZE_FIELDS = ("outer_diameter_m", "base_diameter_m", "aft_diameter_m", "diameter_m", "length_m", "packed_length_m")


def _component(component: str) -> str:
    """Check a component type name.

    Args:
        component: Name to check.

    Returns:
        The same name.

    Raises:
        ValueError: The type does not exist.
    """
    if component not in TYPES:
        # Models often take a block (motor_mount, deploy, position) for a component type.
        if component in BLOCK_DOCS:
            raise ValueError(
                f"{component!r} is a block inside a component, not a component type: {BLOCK_DOCS[component]} "
                "Use describe_component on the component that holds it."
            )
        raise ValueError(f"Unknown component type {component!r}. Use list_components.")
    return component


def _page(items: list[Any], offset: int, size: int = DESIGN_PAGE_SIZE) -> dict[str, Any]:
    """Return one page of a list.

    Args:
        items: Full list.
        offset: First index.
        size: Page size.

    Returns:
        The page, the total, and the next offset or None.

    Raises:
        ValueError: The offset is outside the list.
    """
    if not 0 <= offset <= len(items):
        raise ValueError("offset is outside the result list.")
    end = offset + size
    return {"total": len(items), "items": items[offset:end], "next_offset": end if end < len(items) else None}


def _table(page: dict[str, Any], columns: tuple[str, ...]) -> dict[str, Any]:
    """Turn a page of row objects into column names plus rows of values.

    Listing the column names once instead of on every row roughly halves the tokens a page costs.

    Args:
        page: A page from _page, whose items are dicts.
        columns: Column order; a row without a column gets null there.

    Returns:
        The page with "columns" and "rows" in place of "items".
    """
    rows = [[item.get(column) for column in columns] for item in page.pop("items")]
    return {**page, "columns": list(columns), "rows": rows}


def list_components(parent: str | None = None) -> dict[str, Any]:
    """List component types, or the types allowed directly inside a parent.

    Args:
        parent: A component type, or None for every type.

    Returns:
        Each type's name and one-line description.
    """
    names = list(TYPES) if parent is None else list(TYPES[_component(parent)].children)
    return {"components": [{"type": name, "doc": TYPES[name].doc} for name in names]}


def describe_component(component: str) -> dict[str, Any]:
    """Describe every field and block of one component type.

    Args:
        component: Component type.

    Returns:
        Fields with unit, range, default, "auto" support, permission, and value labels; blocks; children.
    """
    entry = component_fields()["components"][_component(component)]
    blocks = {name: BLOCK_DOCS[name] for name in entry["blocks"]}
    notes = []
    if component in RELATIVE_ANGLE_ONLY:
        notes.append('angle.method accepts only "relative".')
    if component in ROW_INSTANCED:
        notes.append("instances may set separation_m between copies.")
    if "shape" in entry["fields"]:
        ranges = {shape: rng for shape, rng in SHAPE_PARAMETER_RANGES.items() if rng}
        notes.append(f"shape_parameter applies only to these shapes and ranges: {ranges}; set shape with it.")
    notes.extend(
        f"Set at most one of {list(pair)}." for pair in ALTERNATIVES if all(name in entry["fields"] for name in pair)
    )
    return {
        "type": component,
        "doc": entry["doc"],
        "children": entry["children"],
        "fields": entry["fields"],
        "blocks": blocks,
        "notes": notes,
        "presets_available": len(preset_nodes().get(component, {})),
    }


def list_materials(kind: str, query: str | None = None, offset: int = 0) -> dict[str, Any]:
    """List materials of one kind, optionally filtered by a name fragment.

    Args:
        kind: "bulk", "surface" or "line".
        query: Case-insensitive name fragment.
        offset: Page offset.

    Returns:
        One page of names with densities.

    Raises:
        ValueError: The kind is unknown.
    """
    if kind not in ("bulk", "surface", "line"):
        raise ValueError('kind must be "bulk", "surface" or "line".')
    units = {"bulk": "kg/m3", "surface": "kg/m2", "line": "kg/m"}[kind]
    rows = [
        {"name": name, "density": density}
        for name, density in material_names(kind).items()
        if query is None or query.lower() in name.lower()
    ]
    return {"kind": kind, "density_unit": units, **_table(_page(rows, offset), ("name", "density"))}


_MOTOR_COLUMNS = (
    "manufacturer",
    "designation",
    "class",
    "digest",
    "diameter_mm",
    "length_mm",
    "total_impulse_ns",
    "average_thrust_n",
    "burn_time_s",
    "launch_mass_kg",
    "delays",
)
_CURVE_COLUMNS = (
    "digest",
    "total_impulse_ns",
    "average_thrust_n",
    "max_thrust_n",
    "burn_time_s",
    "launch_mass_kg",
    "burnout_mass_kg",
    "delays",
    "source",
)


def _short(value: float | None, places: int) -> float | int:
    """Round a number and drop a trailing .0, which costs tokens and says nothing.

    Args:
        value: Number, or None for zero.
        places: Decimal places to keep.

    Returns:
        The rounded number, as an int when it is whole.
    """
    rounded = round(value or 0.0, places)
    return int(rounded) if rounded == int(rounded) else rounded


def _delays(delays: list[Any]) -> list[Any]:
    """Show ejection delays without trailing .0.

    Args:
        delays: Delays in seconds, or "plugged".

    Returns:
        The same delays, whole seconds as ints.
    """
    return [_short(d, 2) if isinstance(d, float) else d for d in delays]


def _name_matches(motor_set: dict[str, Any], name: str) -> bool:
    """Match a motor by designation, common name, or designation without its suffix, ignoring case.

    Args:
        motor_set: Exported motor set.
        name: What the model asked for, such as "F42T", "F42", "F42T/L" or "F42-4T".

    Returns:
        Whether the set answers to that name.
    """
    wanted = name.strip().lower()
    # Rule books write the delay into the name ("F42-4T" for the F42T with a 4 s delay).
    undelayed = re.sub(r"-\d+(?=[a-z]*$)", "", wanted)
    designation = motor_set["designation"].lower()
    stems = {designation, motor_set["common_name"].lower(), designation.split("/")[0], designation.split("-")[0]}
    return wanted in stems or undelayed in stems


def search_motors(
    manufacturer: str | None = None,
    impulse_class: str | None = None,
    min_total_impulse_ns: float | None = None,
    max_total_impulse_ns: float | None = None,
    diameter_mm: float | None = None,
    min_average_thrust_n: float | None = None,
    max_length_mm: float | None = None,
    query: str | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    """Search OpenRocket's motor list, one row per distinct thrust curve, smallest impulse first.

    Args:
        manufacturer: Manufacturer name, case-insensitive.
        impulse_class: Class letter such as "F".
        min_total_impulse_ns: Lowest total impulse.
        max_total_impulse_ns: Highest total impulse.
        diameter_mm: Motor diameter in millimetres (within 0.5 mm).
        min_average_thrust_n: Lowest average thrust.
        max_length_mm: Longest motor.
        query: Case-insensitive fragment of the designation or common name.
        offset: Page offset.

    Returns:
        One page as columns and rows, with the digest prefix to cite.
    """
    rows = []
    seen = set()
    for motor_set in motors()["motors"]:
        if manufacturer is not None and motor_set["manufacturer"].lower() != manufacturer.lower():
            continue
        if impulse_class is not None and motor_set["impulse_class"] != impulse_class.upper():
            continue
        if diameter_mm is not None and abs(motor_set["diameter_m"] * 1000 - diameter_mm) > 0.5:
            continue
        if max_length_mm is not None and motor_set["length_m"] * 1000 > max_length_mm + 0.5:
            continue
        names = f"{motor_set['designation']} {motor_set['common_name']}".lower()
        if query is not None and query.lower() not in names:
            continue
        for curve in motor_set["curves"]:
            impulse = curve["total_impulse_ns"] or 0.0
            thrust = curve["average_thrust_n"] or 0.0
            if min_total_impulse_ns is not None and impulse < min_total_impulse_ns:
                continue
            if max_total_impulse_ns is not None and impulse > max_total_impulse_ns:
                continue
            if min_average_thrust_n is not None and thrust < min_average_thrust_n:
                continue
            # Some motor sets list the same thrust-curve file twice.
            key = (motor_set["manufacturer"], motor_set["designation"], curve["digest"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "manufacturer": motor_set["manufacturer"],
                    "designation": motor_set["designation"],
                    "class": motor_set["impulse_class"],
                    "digest": curve["digest"][:DIGEST_PREFIX_CHARS],
                    "diameter_mm": _short(motor_set["diameter_m"] * 1000, 1),
                    "length_mm": _short(motor_set["length_m"] * 1000, 1),
                    "total_impulse_ns": _short(impulse, 1),
                    "average_thrust_n": _short(thrust, 1),
                    "burn_time_s": _short(curve["burn_time_s"], 2),
                    "launch_mass_kg": _short(curve["launch_mass_kg"], 4),
                    "delays": _delays(curve["delays"]),
                }
            )
    rows.sort(key=lambda row: (row["total_impulse_ns"], row["manufacturer"], row["designation"]))
    return _table(_page(rows, offset, MOTOR_PAGE_SIZE), _MOTOR_COLUMNS)


def get_motor(manufacturer: str, designation: str) -> dict[str, Any]:
    """Read every thrust curve of one motor.

    Args:
        manufacturer: Manufacturer, case-insensitive.
        designation: Designation, common name, or designation without its suffix ("F42T" finds "F42T/L").

    Returns:
        The matching motor sets, each with its curves as columns and rows. Cite the set's own
        manufacturer and designation, and a digest prefix, in the design.

    Raises:
        ValueError: No motor matches.
    """
    found = []
    for motor_set in motors()["motors"]:
        if motor_set["manufacturer"].lower() != manufacturer.strip().lower() or not _name_matches(
            motor_set, designation
        ):
            continue
        curves, seen = [], set()
        for curve in motor_set["curves"]:
            if curve["digest"] in seen:
                continue
            seen.add(curve["digest"])
            curves.append(
                {
                    "digest": curve["digest"][:DIGEST_PREFIX_CHARS],
                    "total_impulse_ns": _short(curve["total_impulse_ns"], 1),
                    "average_thrust_n": _short(curve["average_thrust_n"], 1),
                    "max_thrust_n": _short(curve["max_thrust_n"], 1),
                    "burn_time_s": _short(curve["burn_time_s"], 2),
                    "launch_mass_kg": _short(curve["launch_mass_kg"], 4),
                    "burnout_mass_kg": _short(curve["burnout_mass_kg"], 4),
                    "delays": _delays(curve["delays"]),
                    "source": (curve.get("description") or "").split("\n")[0][:80],
                }
            )
        found.append(
            {
                "manufacturer": motor_set["manufacturer"],
                "designation": motor_set["designation"],
                "common_name": motor_set["common_name"],
                "class": motor_set["impulse_class"],
                "type": motor_set.get("type"),
                "diameter_mm": _short(motor_set["diameter_m"] * 1000, 1),
                "length_mm": _short(motor_set["length_m"] * 1000, 1),
                "curve_columns": list(_CURVE_COLUMNS),
                "curves": [[c[k] for k in _CURVE_COLUMNS] for c in curves],
            }
        )
    if not found:
        raise ValueError(f"No motor {manufacturer} {designation}. Use search_motors.")
    return {"motors": found}


def search_presets(
    component: str,
    query: str | None = None,
    min_diameter_m: float | None = None,
    max_diameter_m: float | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    """Search Parts Library presets for a component type.

    Args:
        component: Component type.
        query: Case-insensitive fragment of manufacturer or part number.
        min_diameter_m: Smallest main diameter.
        max_diameter_m: Largest main diameter.
        offset: Page offset.

    Returns:
        One page of preset IDs with names and main sizes.
    """
    nodes = preset_nodes().get(_component(component), {})
    rows = []
    for preset_id, node in nodes.items():
        entry = OPENROCKET_PRESETS[preset_id]
        name = f"{entry['manufacturer']} {entry['part_number']}"
        diameter = next(
            (
                node[k]
                for k in ("outer_diameter_m", "base_diameter_m", "aft_diameter_m", "diameter_m")
                if isinstance(node.get(k), float)
            ),
            None,
        )
        if query is not None and query.lower() not in name.lower():
            continue
        if min_diameter_m is not None and (diameter is None or diameter < min_diameter_m):
            continue
        if max_diameter_m is not None and (diameter is None or diameter > max_diameter_m):
            continue
        rows.append({"preset": preset_id, "name": name, **{k: node[k] for k in _SIZE_FIELDS if k in node}})
    page = _page(rows, offset)
    columns = ("preset", "name", *(k for k in _SIZE_FIELDS if any(k in row for row in page["items"])))
    return {"component": component, **_table(page, columns)}


def get_preset(component: str, preset_id: str) -> dict[str, Any]:
    """Return a preset as a design JSON node ready to paste.

    Args:
        component: Component type.
        preset_id: Parts Library ID.

    Returns:
        The node, including its "preset" field.

    Raises:
        ValueError: The component type does not take this preset.
    """
    node = preset_nodes().get(_component(component), {}).get(preset_id)
    if node is None:
        raise ValueError(f"{component} has no preset {preset_id!r}. Use search_presets.")
    return {"node": node}


def get_rules() -> dict[str, Any]:
    """Summarise the design format: envelope, nesting, value lists, cross-field rules, and caps.

    Returns:
        The rules as data.
    """
    fields = component_fields()
    return {
        "envelope": {
            "rocket": "the design tree (type rocket)",
            "declared_target_m": "only for briefs with a declared objective",
        },
        "units": "Field names end in their unit: _m metres, _kg, _kg_m3, _s seconds, _deg degrees. Sizes are diameters.",
        "nesting": {name: list(spec.children) for name, spec in TYPES.items() if spec.children},
        "block_values": fields["block_values"],
        "cluster_layouts": list(CLUSTER_LAYOUTS),
        "rules": [
            "Unknown keys are rejected; every node needs a type.",
            "position.offset_m is positive toward the tail whatever position.from is: an internal part placed "
            "from bottom needs 0 or a negative offset, and from top 0 or a positive one.",
            "declared_target_m belongs only in briefs whose objective is declared; elsewhere it is illegal.",
            "Nose cones, body tubes and transitions in a stage join end to end in the order listed.",
            f"Set at most one of each pair: {[list(p) for p in ALTERNATIVES]}.",
            f"shape_parameter ranges by shape: { {s: r for s, r in SHAPE_PARAMETER_RANGES.items() if r} }.",
            "clipped is only for ellipsoid and power shapes.",
            "tab_length_m, tab_offset_m and tab_offset_from need tab_height_m above 0.",
            f"angle.method other than relative is refused for {sorted(RELATIVE_ANGLE_ONLY)}.",
            "A motor with several thrust curves needs motor.digest; the ejection delay must be one the curve is sold with.",
            "custom_reference_length_m needs reference_type custom.",
            "Values OpenRocket would silently change (for example a wall thicker than the radius) are refused.",
            "Payloads are mass_component parts with mass_type payload, inside a hollow airframe part.",
        ],
        "caps": {
            "max_design_chars": MAX_DESIGN_CHARS,
            "max_components": MAX_COMPONENTS,
            "max_depth": MAX_DEPTH,
            "max_stages": MAX_STAGES,
            "max_instances": MAX_INSTANCES,
            "max_freeform_points": MAX_FREEFORM_POINTS,
        },
    }


def validate_design(design: dict[str, Any] | str, brief_id: str) -> dict[str, Any]:
    """Check a design against the format and the brief's static limits, without flying it.

    Args:
        design: The full submission object, or the same object as JSON text.
        brief_id: The brief being answered.

    Returns:
        The status, format problems, and static check results. No flight results.
    """
    # Some models send the submission as JSON text; it is graded as the same text they would submit.
    problem = unparseable_design(design)
    if problem is not None:
        return {"status": "unparseable", "issues": [problem], "checks": []}
    return precheck(find_brief(brief_id), design if isinstance(design, str) else json.dumps(design))


def submit_design(design: dict[str, Any] | str, brief_id: str) -> dict[str, Any]:
    """Accept the final submission; the episode ends and the design is flown and graded.

    The Halo environment ends the episode when this tool is called. Outside Halo, this returns the same
    static check as validate_design, marked as submitted, and saves the design into the folder named by
    OPENROCKET_SUBMISSION_DIR when that is set, for the harness to grade.

    Args:
        design: The full submission object, or the same object as JSON text.
        brief_id: The brief being answered.

    Returns:
        The static check result with "submitted": true.

    Raises:
        ValueError: The design is text that is not a JSON object; nothing is submitted.
    """
    problem = unparseable_design(design)
    if problem is not None:
        raise ValueError(f"Not submitted: {problem} Fix it and call submit_design again.")
    result = {"submitted": True, **validate_design(design, brief_id)}
    folder = os.environ.get(SUBMISSION_DIR_ENV)
    if folder:
        # A harness without Halo grades what is saved here; the brief ID is checked above.
        path = Path(folder) / f"{brief_id}-{time.strftime('%Y%m%dT%H%M%S')}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(design if isinstance(design, str) else json.dumps(design), encoding="utf-8")
    return result


def _bracket_counts(text: str) -> dict[str, int]:
    """Count braces and square brackets that sit outside JSON strings.

    Args:
        text: JSON text.

    Returns:
        Counts of each bracket character.
    """
    counts = dict.fromkeys("{}[]", 0)
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in counts:
            counts[char] += 1
    return counts


def json_problem(text: str) -> str | None:
    """Describe where JSON text breaks, with the text around the break and the bracket balance.

    Models that retype a long design often miscount closing brackets; showing where parsing stopped and
    how many brackets are unbalanced lets them repair the text instead of rewriting it.

    Args:
        text: JSON text.

    Returns:
        The problem, or None when the text parses.
    """
    try:
        json.loads(text)
    except json.JSONDecodeError as error:
        start = max(0, error.pos - 80)
        around = text[start : error.pos] + " <<HERE>> " + text[error.pos : error.pos + 40]
        counts = _bracket_counts(text)
        balance = []
        if counts["{"] != counts["}"]:
            balance.append(f"{counts['{']} '{{' but {counts['}']} '}}'")
        if counts["["] != counts["]"]:
            balance.append(f"{counts['[']} '[' but {counts[']']} ']'")
        tally = f" Outside strings it has {'; '.join(balance)}." if balance else " Its brackets balance."
        return (
            f"design is not valid JSON: {error.msg} at character {error.pos} of {len(text)}. "
            f"Text around the break: ...{around}...{tally} Fix the text there, or pass the design as a JSON object."
        )
    return None


def unparseable_design(design: object) -> str | None:
    """Explain why a submission argument is not a JSON object, if it is not.

    A submission given as text with broken brackets is a transcription slip, not a design decision, so
    submit_design refuses it and the model can try again; anything that parses is graded as it is.

    Args:
        design: The design argument of submit_design.

    Returns:
        The problem, or None when the design is an object or text holding one.
    """
    if isinstance(design, dict):
        return None
    if not isinstance(design, str):
        return "design must be a JSON object."
    problem = json_problem(design)
    if problem is not None:
        return problem
    return None if isinstance(json.loads(design), dict) else "design must be a JSON object."


def read_brief(brief_id: str) -> dict[str, Any]:
    """Return a brief's prompt, exactly as the Halo dataset gives it to the model.

    Served only in harness mode (OPENROCKET_SUBMISSION_DIR set), for agents that receive the brief
    through a tool instead of the first message.

    Args:
        brief_id: The brief to read.

    Returns:
        The brief ID and its rendered prompt.
    """
    return {"brief_id": brief_id, "prompt": render_prompt(find_brief(brief_id))}
