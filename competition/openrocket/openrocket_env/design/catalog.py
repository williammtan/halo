"""Read the motor list, materials, field catalog, and preset nodes exported from OpenRocket 24.12."""

import json
import math
from functools import cache
from typing import Any
from zipfile import ZipFile

from openrocket_env.constants.design import (
    COMPONENT_FIELDS_FILE,
    MATERIALS_FILE,
    MOTORS_FILE,
    PRESET_NODES_FILE,
    PRESET_NODES_MEMBER,
)
from openrocket_env.constants.native_presets import OPENROCKET_PARTS_LIBRARY_SHA256
from openrocket_env.constants.simulation import ENGINE_VERSION


def _check_version(snapshot: dict[str, Any], name: str) -> dict[str, Any]:
    """Refuse a snapshot exported from a different OpenRocket release.

    Args:
        snapshot: Parsed export.
        name: File name, for the error message.

    Returns:
        The same snapshot.

    Raises:
        ValueError: The snapshot comes from another release.
    """
    if snapshot.get("openrocket_version") != ENGINE_VERSION:
        raise ValueError(f"{name} was not exported from OpenRocket {ENGINE_VERSION}.")
    return snapshot


@cache
def motors() -> dict[str, Any]:
    """Load OpenRocket's motor list.

    Returns:
        The motor export with every motor set and thrust curve.
    """
    return _check_version(json.loads(MOTORS_FILE.read_text(encoding="utf-8")), MOTORS_FILE.name)


@cache
def materials() -> dict[str, Any]:
    """Load OpenRocket's material lists and the materials that ship with presets.

    Returns:
        The material export.
    """
    return _check_version(json.loads(MATERIALS_FILE.read_text(encoding="utf-8")), MATERIALS_FILE.name)


@cache
def component_fields() -> dict[str, Any]:
    """Load the field catalog with defaults and value labels.

    Returns:
        The component field export.
    """
    return _check_version(json.loads(COMPONENT_FIELDS_FILE.read_text(encoding="utf-8")), COMPONENT_FIELDS_FILE.name)


@cache
def preset_nodes() -> dict[str, dict[str, Any]]:
    """Load every Parts Library preset as a design JSON node, keyed by component type.

    Returns:
        Nodes by component type and preset ID.

    Raises:
        ValueError: The export does not match the pinned Parts Library.
    """
    with ZipFile(PRESET_NODES_FILE) as archive:
        snapshot = _check_version(json.loads(archive.read(PRESET_NODES_MEMBER)), PRESET_NODES_FILE.name)
    if snapshot["parts_library_sha256"] != OPENROCKET_PARTS_LIBRARY_SHA256:
        raise ValueError("The preset nodes do not match the pinned Parts Library.")
    return snapshot["nodes"]


@cache
def excluded_presets() -> dict[str, dict[str, list[str]]]:
    """List Parts Library presets left out of the catalog because their own data is inconsistent.

    Returns:
        Validation problems by component type and preset ID.
    """
    with ZipFile(PRESET_NODES_FILE) as archive:
        return json.loads(archive.read(PRESET_NODES_MEMBER)).get("excluded", {})


def _material_rows(kind: str, data: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """List a kind's materials with JSON name, OpenRocket name, and density.

    Args:
        kind: "bulk", "surface" or "line".
        data: A material export; defaults to the bundled one.

    Returns:
        OpenRocket's listed materials first, then preset materials.
    """
    data = materials() if data is None else data
    listed = [{"name": m["name"], "openrocket_name": m["name"], "density": m["density"]} for m in data[kind]]
    return listed + list(data.get("preset_materials", {}).get(kind, []))


@cache
def material_names(kind: str) -> dict[str, float]:
    """List every material name usable for a kind, with its density.

    Args:
        kind: "bulk", "surface" or "line".

    Returns:
        Densities keyed by JSON name.
    """
    return {row["name"]: row["density"] for row in _material_rows(kind)}


def preset_material(kind: str, name: str) -> tuple[str, float] | None:
    """Find a preset material by its JSON name.

    Args:
        kind: "bulk", "surface" or "line".
        name: JSON material name.

    Returns:
        OpenRocket's name and the density, or None if no preset material has this name.
    """
    for row in materials()["preset_materials"][kind]:
        if row["name"] == name:
            return row["openrocket_name"], float(row["density"])
    return None


def material_json_name(kind: str, openrocket_name: str, density: float, data: dict[str, Any] | None = None) -> str:
    """Name a material read from OpenRocket the way the design JSON names it.

    Args:
        kind: "bulk", "surface" or "line".
        openrocket_name: Name OpenRocket reports.
        density: Density OpenRocket reports.
        data: A material export; defaults to the bundled one.

    Returns:
        The JSON name, or OpenRocket's name for a material not in any list.
    """
    for row in _material_rows(kind, data):
        if row["openrocket_name"] == openrocket_name and math.isclose(row["density"], density, rel_tol=1e-9):
            return row["name"]
    return openrocket_name


@cache
def motor_index() -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Index motor sets by manufacturer and by designation or common name.

    Returns:
        Motor sets keyed by (manufacturer, name), for both names of each set.
    """
    index: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for motor_set in motors()["motors"]:
        for name in {motor_set["designation"], motor_set["common_name"]}:
            index.setdefault((motor_set["manufacturer"], name), []).append(motor_set)
    return index


@cache
def curve_index() -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """Index thrust curves by digest.

    Returns:
        (motor set, curve) pairs keyed by digest.
    """
    return {curve["digest"]: (motor_set, curve) for motor_set in motors()["motors"] for curve in motor_set["curves"]}


def matching_curves(manufacturer: str, designation: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """List the thrust curves of the motor sets a manufacturer and name select.

    Args:
        manufacturer: Manufacturer name as OpenRocket spells it.
        designation: Designation or common name.

    Returns:
        (motor set, curve) pairs.
    """
    return [
        (motor_set, curve)
        for motor_set in motor_index().get((manufacturer, designation), [])
        for curve in motor_set["curves"]
    ]
