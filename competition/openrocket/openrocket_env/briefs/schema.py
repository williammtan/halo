"""Define the competition brief format and validate briefs without OpenRocket."""

import math
import re
from collections.abc import Callable
from typing import Any

from openrocket_env.constants.briefs import (
    BRIEF_FAMILIES,
    BRIEF_ID_PATTERN,
    IMPULSE_CLASS_MAX_NS,
    OBJECTIVE_KINDS,
    PAYLOAD_KINDS,
    PAYLOAD_MASS_RULES,
    PERMISSIONS,
    RECOVERY_DEVICES,
    STABILITY_BASES,
    VERIFICATION_LEVELS,
)

Brief = dict[str, Any]
Check = Callable[[Any], str | None]
Spec = dict[str, tuple[Check | None, bool]]
_SLUG = re.compile(BRIEF_ID_PATTERN)


def _number(minimum: float | None = None, maximum: float | None = None, *, strict: bool = True) -> Check:
    """Build a check for a finite number within optional bounds.

    Args:
        minimum: Lowest allowed value.
        maximum: Highest allowed value.
        strict: Exclude the minimum itself.

    Returns:
        A function that returns an error message or None.
    """

    def check(value: Any) -> str | None:
        """Return why the value is not an allowed number."""
        if type(value) not in (int, float) or not math.isfinite(value):
            return "must be a finite number"
        if minimum is not None and (value <= minimum if strict else value < minimum):
            return f"must be {'above' if strict else 'at least'} {minimum}"
        if maximum is not None and value > maximum:
            return f"must be at most {maximum}"
        return None

    return check


def _integer(minimum: int) -> Check:
    """Build a check for an integer of at least the minimum.

    Args:
        minimum: Lowest allowed value.

    Returns:
        A function that returns an error message or None.
    """

    def check(value: Any) -> str | None:
        """Return why the value is not an allowed integer."""
        if type(value) is not int or value < minimum:
            return f"must be an integer of at least {minimum}"
        return None

    return check


def _choice(options: tuple[str, ...]) -> Check:
    """Build a check for one string from a fixed list.

    Args:
        options: Allowed values.

    Returns:
        A function that returns an error message or None.
    """

    def check(value: Any) -> str | None:
        """Return why the value is not one of the options."""
        return None if value in options else f"must be one of {list(options)}"

    return check


def _text(value: Any) -> str | None:
    """Return why a value is not nonempty text.

    Args:
        value: Value to check.

    Returns:
        An error message or None.
    """
    return None if isinstance(value, str) and value.strip() else "must be nonempty text"


def _flag(value: Any) -> str | None:
    """Return why a value is not a boolean.

    Args:
        value: Value to check.

    Returns:
        An error message or None.
    """
    return None if type(value) is bool else "must be true or false"


def _strings(value: Any) -> str | None:
    """Return why a value is not a list of nonempty strings.

    Args:
        value: Value to check.

    Returns:
        An error message or None.
    """
    if not isinstance(value, list) or any(_text(item) for item in value):
        return "must be a list of nonempty strings"
    return None


SOURCE: Spec = {
    "contest": (_text, True),
    "edition": (_text, True),
    "url": (_text, True),
    "sections": (_text, True),
    "verification": (_choice(VERIFICATION_LEVELS), True),
}
OBJECTIVE: Spec = {
    "kind": (_choice(OBJECTIVE_KINDS), True),
    "shown": (_text, True),
    "target_m": (_number(0), False),
    "min_m": (_number(0), False),
    "max_m": (_number(0), False),
    "draw_min_m": (_number(0), False),
    "draw_max_m": (_number(0), False),
    "draw_step_m": (_number(0), False),
}
PAYLOAD: Spec = {
    "kind": (_choice(PAYLOAD_KINDS), True),
    "count": (_integer(1), True),
    "mass_kg": (_number(0), True),
    "mass_rule": (_choice(PAYLOAD_MASS_RULES), True),
    "min_container_diameter_m": (_number(0), False),
    "min_container_length_m": (_number(0), False),
    "description": (_text, True),
}
MOTORS: Spec = {
    "max_total_impulse_ns": (_number(0), False),
    "max_class": (_choice(tuple(IMPULSE_CLASS_MAX_NS)), False),
    "max_motor_impulse_ns": (_number(0), False),
    "allowed": (None, False),
    "diameter_m": (_number(0), False),
    "max_motors": (_integer(1), False),
    "max_stages": (_integer(1), True),
    "boosters_allowed": (_flag, True),
    "all_ignite_at_launch": (_flag, True),
}
AIRFRAME: Spec = {
    "max_liftoff_mass_kg": (_number(0), False),
    "min_liftoff_mass_kg": (_number(0), False),
    "min_length_m": (_number(0), False),
    "max_length_m": (_number(0), False),
    "min_body_diameter_m": (_number(0), False),
    "min_length_to_diameter": (_number(0), False),
    "max_ballast_fraction": (_number(0, strict=False), False),
    "two_diameters": (None, False),
}
TWO_DIAMETERS: Spec = {
    "min_large_diameter_m": (_number(0), True),
    "min_large_length_m": (_number(0), True),
    "min_difference_m": (_number(0), True),
}
RECOVERY: Spec = {
    "device": (_choice(RECOVERY_DEVICES), True),
    "every_section_recovered": (_flag, True),
    "dual_deploy": (None, False),
}
DUAL_DEPLOY: Spec = {
    "main_min_altitude_m": (_number(0, strict=False), False),
    "main_max_altitude_m": (_number(0), False),
    "drogue_min_mps": (_number(0, strict=False), False),
    "drogue_max_mps": (_number(0), False),
}
STABILITY: Spec = {
    "basis": (_choice(STABILITY_BASES), True),
    "min": (_number(0, strict=False), True),
    "max": (_number(0), False),
    "max_at_rail_exit": (_number(0), False),
}
SAFETY: Spec = {
    "stability": (None, True),
    "min_rail_exit_mps": (_number(0), False),
    "min_thrust_to_weight": (_number(0), False),
    "max_mach": (_number(0), False),
    "max_landing_speed_mps": (_number(0), False),
    "max_landing_energy_j": (_number(0), False),
    "max_descent_time_s": (_number(0), False),
    "max_drift_m": (_number(0), False),
    "max_apogee_m": (_number(0), False),
}
WIND_LEVEL: Spec = {
    "altitude_m": (_number(0, strict=False), True),
    "speed_mps": (_number(0, strict=False), True),
    "direction_deg": (_number(-360, 360, strict=False), True),
    "turbulence_intensity": (_number(0, 1, strict=False), False),
}
CONDITION: Spec = {
    "id": (_text, True),
    "wind_speed_mps": (_number(0, strict=False), False),
    "wind_levels": (None, False),
    "wind_altitude_reference": (_choice(("agl", "msl")), False),
    "turbulence_intensity": (_number(0, 1, strict=False), False),
    "wind_direction_deg": (_number(-360, 360, strict=False), False),
}
LAUNCH: Spec = {
    "rod_length_m": (_number(0), True),
    "rod_angle_deg": (_number(0, 60, strict=False), True),
    "into_wind": (_flag, True),
    "site_altitude_m": (_number(-500, 9000, strict=False), True),
    "latitude_deg": (_number(-90, 90, strict=False), True),
    "longitude_deg": (_number(-180, 180, strict=False), False),
    "conditions": (None, True),
    "time_step_s": (_number(0, 1), False),
    "max_time_s": (_number(0), False),
    "rod_direction_deg": (_number(-360, 360, strict=False), False),
    "geodetic_method": (_choice(("flat", "spherical", "wgs84")), False),
    "temperature_k": (_number(150, 350), False),
    "pressure_pa": (_number(10_000, 120_000), False),
    "max_step_angle_deg": (_number(0, 90), False),
    "perfect_finish": (_flag, False),
}
BRIEF: Spec = {
    "brief_id": (lambda v: None if isinstance(v, str) and _SLUG.match(v) else "must be a lowercase slug", True),
    "title": (_text, True),
    "family": (_choice(BRIEF_FAMILIES), True),
    "tier": (_integer(1), True),
    "source": (None, True),
    "units_shown": (_choice(("ft", "m")), True),
    "mission": (_text, True),
    "objective": (None, True),
    "payload": (None, True),
    "motors": (None, True),
    "airframe": (None, True),
    "recovery": (None, True),
    "safety": (None, True),
    "launch": (None, True),
    "permissions": (None, True),
    "benchmark_defaults": (_strings, True),
    "not_modelled": (_strings, True),
    "notes": (_text, False),
}


def _section(value: Any, spec: Spec, path: str, errors: list[str]) -> bool:
    """Check one object's keys and simple field values against its spec.

    Args:
        value: Object to check.
        spec: Field checks and whether each field is required.
        path: Dotted path of the object, for messages.
        errors: List that receives error messages.

    Returns:
        Whether the value was an object, so nested checks can continue.
    """
    if not isinstance(value, dict):
        errors.append(f"{path}: must be an object")
        return False
    errors.extend(f"{path}.{key}: unknown field" for key in sorted(set(value) - set(spec)))
    for key, (check, required) in spec.items():
        if key not in value:
            if required:
                errors.append(f"{path}.{key}: required")
            continue
        problem = check(value[key]) if check else None
        if problem:
            errors.append(f"{path}.{key}: {problem}")
    return True


def _objective_errors(objective: dict[str, Any], errors: list[str]) -> None:
    """Check that an objective has the fields its kind needs.

    Args:
        objective: The brief's objective.
        errors: List that receives error messages.
    """
    needs = {
        "point": {"target_m"},
        "band": {"target_m", "min_m", "max_m"},
        "declared": {"min_m", "max_m"},
        "drawn": {"target_m", "draw_min_m", "draw_max_m", "draw_step_m"},
    }.get(objective.get("kind"), set())
    errors.extend(
        f"objective.{key}: required for {objective.get('kind')} objectives" for key in sorted(needs - set(objective))
    )
    low = objective.get("min_m", objective.get("draw_min_m"))
    high = objective.get("max_m", objective.get("draw_max_m"))
    target = objective.get("target_m")
    if isinstance(low, (int, float)) and isinstance(high, (int, float)):
        if low >= high:
            errors.append("objective: the lower bound must be below the upper bound")
        if isinstance(target, (int, float)) and not low <= target <= high:
            errors.append("objective.target_m: must lie inside its range")


def validate_brief(brief: Any) -> list[str]:
    """List every problem with a brief's structure and values.

    Args:
        brief: Parsed brief JSON.

    Returns:
        Error messages with dotted paths; empty when the brief is valid.
    """
    errors: list[str] = []
    if not _section(brief, BRIEF, "brief", errors):
        return errors
    _section(brief.get("source"), SOURCE, "source", errors)
    if _section(brief.get("objective"), OBJECTIVE, "objective", errors):
        _objective_errors(brief["objective"], errors)
    if brief.get("payload") is not None:
        _section(brief["payload"], PAYLOAD, "payload", errors)
    if _section(brief.get("motors"), MOTORS, "motors", errors):
        allowed = brief["motors"].get("allowed")
        if allowed is not None and (
            not isinstance(allowed, list)
            or not allowed
            or any(not isinstance(m, dict) or set(m) != {"manufacturer", "designation"} for m in allowed)
        ):
            errors.append("motors.allowed: must be a nonempty list of {manufacturer, designation}")
    if _section(brief.get("airframe"), AIRFRAME, "airframe", errors) and "two_diameters" in brief["airframe"]:
        _section(brief["airframe"]["two_diameters"], TWO_DIAMETERS, "airframe.two_diameters", errors)
    if _section(brief.get("recovery"), RECOVERY, "recovery", errors) and "dual_deploy" in brief["recovery"]:
        _section(brief["recovery"]["dual_deploy"], DUAL_DEPLOY, "recovery.dual_deploy", errors)
    if _section(brief.get("safety"), SAFETY, "safety", errors) and "stability" in brief["safety"]:
        _section(brief["safety"]["stability"], STABILITY, "safety.stability", errors)
    if _section(brief.get("launch"), LAUNCH, "launch", errors):
        conditions = brief["launch"].get("conditions")
        if not isinstance(conditions, list) or not conditions:
            errors.append("launch.conditions: must be a nonempty list")
        else:
            for index, condition in enumerate(conditions):
                path = f"launch.conditions[{index}]"
                if not _section(condition, CONDITION, path, errors):
                    continue
                levels = condition.get("wind_levels")
                if ("wind_speed_mps" in condition) == (levels is not None):
                    errors.append(f"{path}: give exactly one of wind_speed_mps and wind_levels")
                if levels is not None:
                    if not isinstance(levels, list) or not levels:
                        errors.append(f"{path}.wind_levels: must be a nonempty list")
                    else:
                        for level_index, level in enumerate(levels):
                            _section(level, WIND_LEVEL, f"{path}.wind_levels[{level_index}]", errors)
                        altitudes = [lv.get("altitude_m") for lv in levels if isinstance(lv, dict)]
                        if len(altitudes) != len(set(altitudes)):
                            errors.append(f"{path}.wind_levels: altitudes must be distinct")
            ids = [c.get("id") for c in conditions if isinstance(c, dict)]
            if len(ids) != len(set(ids)):
                errors.append("launch.conditions: ids must be unique")
    launch = brief.get("launch")
    if isinstance(launch, dict):
        if "rod_direction_deg" in launch and launch.get("into_wind") is not False:
            errors.append("launch.rod_direction_deg: only used when into_wind is false")
        if ("temperature_k" in launch) != ("pressure_pa" in launch):
            errors.append("launch: give temperature_k and pressure_pa together, or neither for the standard atmosphere")
    permissions = brief.get("permissions")
    if not isinstance(permissions, list) or any(p not in PERMISSIONS for p in permissions):
        errors.append(f"permissions: must be a list drawn from {list(PERMISSIONS)}")
    defaults = brief.get("benchmark_defaults")
    errors.extend(
        f"benchmark_defaults: {path!r} does not name a field in this brief"
        for path in (defaults if isinstance(defaults, list) else [])
        if not _path_exists(brief, path)
    )
    return errors


def _path_exists(brief: Brief, path: str) -> bool:
    """Check that a dotted path names a field present in the brief.

    Args:
        brief: Parsed brief.
        path: Dotted path such as "safety.stability.min" or "launch.conditions".

    Returns:
        Whether the path resolves.
    """
    node: Any = brief
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True
