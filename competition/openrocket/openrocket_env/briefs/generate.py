"""Sample training briefs (tier 3) as variations of the tier 1 contest structures, without OpenRocket.

A generated brief is built from one archetype per tier 1 family. Its numbers come from the ranges in
openrocket_env/constants/generate.py, its motor list from OpenRocket's catalog, and its mission sentence
from a template that states only what is checked or scored. The target sampled here is provisional:
halo_integration/generate_briefs.py replaces it with one a probe flight shows is reachable. Everything is
deterministic given the seed and index.
"""

from __future__ import annotations

import copy
import math
import re
from random import Random
from typing import Any

from openrocket_env.briefs.render import render_prompt
from openrocket_env.briefs.schema import Brief, validate_brief
from openrocket_env.constants.briefs import FEET_TO_M, IMPULSE_CLASS_MAX_NS
from openrocket_env.constants.generate import (
    ARCHETYPES,
    BAND_HALF_WIDTH,
    CLUB_CLASSES,
    DECLARED_HALF_WIDTH,
    DECONTAMINATION_IMPULSE_FRACTION,
    DECONTAMINATION_TARGET_FRACTION,
    DRAW_STEP_M,
    DUAL_DEPLOY_DROGUE_MPS,
    DUAL_DEPLOY_MAIN_MAX_M,
    EGG_LANDING_SPEED_MPS,
    GENERATED_ID_PREFIX,
    GENERATED_TIER,
    GENERATOR_VERSION,
    HEN_EGG_DIAMETER_M,
    HEN_EGG_MASS_KG,
    HIGH_POWER_LANDING_SPEEDS_MPS,
    MODEL_LANDING_SPEED_MPS,
    OBJECTIVE_MIX,
    PAYLOAD_ENVELOPES,
    QUAIL_EGG_MASS_KG,
    RAIL_EXIT_SPEEDS_MPS,
    RAIL_TILTS_DEG,
    RAILS_M,
    SCHOOL_CLASSES_EGG,
    SCHOOL_CLASSES_QUAIL,
    SCHOOL_LIST_MANUFACTURERS,
    SCHOOL_LIST_SIZE,
    SITE_ALTITUDES_M,
    SPORTING_MOTOR_IMPULSE_NS,
    SPORTING_TOTAL_IMPULSE_NS,
    STABILITY_MINS_CAL,
    STANDARD_PAYLOAD,
    TARGET_RANGE_M,
    TARGET_STEP_FT,
    TARGET_STEP_M,
    THRUST_TO_WEIGHT_MINS,
    UNIVERSITY_CLASSES,
    UNIVERSITY_PAYLOAD_KG,
    UNSCORED_MISSION_TERMS,
    WIND_SETS_MPS,
)
from openrocket_env.design.catalog import matching_curves, motors

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_PAYLOAD = re.compile(r"\b(payloads?|eggs?|cargo)\b", re.IGNORECASE)
_UNSCORED = re.compile(r"\b(" + "|".join(re.escape(t) for t in UNSCORED_MISSION_TERMS) + r")\b", re.IGNORECASE)


def generated_id(seed: int, index: int) -> str:
    """Name a generated brief.

    Args:
        seed: Generator seed.
        index: Candidate number within the seed.

    Returns:
        A slug such as "gen-s7-0042"; the prefix keeps it apart from every tier 1 ID.
    """
    return f"{GENERATED_ID_PREFIX}-s{seed}-{index:04d}"


def _round_to(value: float, step: float) -> float:
    """Round a value to the nearest multiple of a step.

    Args:
        value: The value.
        step: The step.

    Returns:
        The rounded value.
    """
    return round(value / step) * step


def _shown(metres: float, units: str) -> str:
    """Write an altitude the way the brief shows it.

    Args:
        metres: Altitude in metres.
        units: "ft" or "m".

    Returns:
        Text such as "750 ft" or "300 m".
    """
    if units == "ft":
        return f"{metres / FEET_TO_M:,.0f} ft"
    return f"{metres:,.0f} m"


def round_target(metres: float, units: str) -> float:
    """Round a target to a whole step in the units the brief shows.

    Args:
        metres: Target in metres.
        units: "ft" or "m".

    Returns:
        The rounded target in metres.
    """
    if units == "ft":
        return round(_round_to(metres / FEET_TO_M, TARGET_STEP_FT) * FEET_TO_M, 4)
    return _round_to(metres, TARGET_STEP_M)


def _school_motor_list(rng: Random, max_class: str) -> list[dict[str, str]]:
    """Sample a named-motor allow-list of model-rocket motors up to a class.

    Args:
        rng: Random source.
        max_class: Highest impulse class on the list.

    Returns:
        Manufacturer and designation pairs, each with a thrust curve in OpenRocket that a design can use.
    """
    classes = list(IMPULSE_CLASS_MAX_NS)
    pool = sorted(
        {
            (m["manufacturer"], m["designation"])
            for m in motors()["motors"]
            if m["manufacturer"] in SCHOOL_LIST_MANUFACTURERS
            and m["impulse_class"] in classes
            and classes.index(m["impulse_class"]) <= classes.index(max_class)
            and classes.index(m["impulse_class"]) >= classes.index("C")
        }
    )
    # A curve with no listed delay refuses every ejection delay, so no design can use it.
    pool = [pair for pair in pool if any(curve["delays"] for _, curve in matching_curves(*pair))]
    size = min(len(pool), rng.randint(*SCHOOL_LIST_SIZE))
    picked = sorted(rng.sample(pool, size))
    return [{"manufacturer": manufacturer, "designation": designation} for manufacturer, designation in picked]


def _school_egg(rng: Random) -> tuple[str, dict[str, Any]]:
    """Sample the parts of a school egg-lofting brief.

    Args:
        rng: Random source.

    Returns:
        The target-range key and the brief sections.
    """
    if rng.random() < 0.3:
        max_class = rng.choice(SCHOOL_CLASSES_QUAIL)
        return "school_egg_quail", {
            "units_shown": "ft",
            "payload": {
                "kind": "quail_eggs",
                "count": 1,
                "mass_kg": QUAIL_EGG_MASS_KG,
                "mass_rule": "exact",
                "description": "One raw quail egg (about 10 g), fully enclosed",
            },
            "motors": {
                "max_total_impulse_ns": IMPULSE_CLASS_MAX_NS[max_class],
                "max_class": max_class,
                "max_motors": 1,
            },
            "airframe": {"max_liftoff_mass_kg": 0.15, "min_length_m": 0.3},
            "recovery": {"device": "parachute", "every_section_recovered": True},
            "safety": {"stability": {"basis": "calibers", "min": 1.0}, "max_landing_speed_mps": EGG_LANDING_SPEED_MPS},
        }
    count = rng.choice((1, 2))
    max_class = rng.choice(SCHOOL_CLASSES_EGG)
    motor_rules: dict[str, Any] = {"max_total_impulse_ns": IMPULSE_CLASS_MAX_NS[max_class], "max_class": max_class}
    if rng.random() < 0.5:
        motor_rules["allowed"] = _school_motor_list(rng, max_class)
    if rng.random() < 0.5:
        motor_rules["max_motors"] = 1
    airframe: dict[str, Any] = {"max_liftoff_mass_kg": 0.65, "min_length_m": rng.choice((0.5, 0.65))}
    shape = rng.random()
    if shape < 0.4:
        airframe["two_diameters"] = {
            "min_large_diameter_m": 0.066,
            "min_large_length_m": 0.3,
            "min_difference_m": 0.009,
        }
    elif shape < 0.7:
        airframe["min_body_diameter_m"] = rng.choice((0.047, 0.05, 0.055))
    safety: dict[str, Any] = {
        "stability": {"basis": "calibers", "min": 1.0},
        "max_landing_speed_mps": EGG_LANDING_SPEED_MPS,
    }
    if rng.random() < 0.3:
        safety["stability"] = {"basis": "calibers", "min": 1.5, "max": 6.0}
        safety["min_rail_exit_mps"] = rng.choice((15.0, 18.0))
    eggs = "One raw hen's egg, 55 to 63 g" if count == 1 else "Two raw hen's eggs, 55 to 63 g each"
    return "school_egg", {
        "units_shown": "ft",
        "payload": {
            "kind": "eggs",
            "count": count,
            "mass_kg": HEN_EGG_MASS_KG,
            "mass_rule": "exact",
            "min_container_diameter_m": HEN_EGG_DIAMETER_M,
            "description": f"{eggs}, up to 45 mm diameter, completely enclosed",
        },
        "motors": motor_rules,
        "airframe": airframe,
        "recovery": {"device": "parachute", "every_section_recovered": True},
        "safety": safety,
    }


def _university(rng: Random) -> tuple[str, dict[str, Any]]:
    """Sample the parts of a university high-power brief.

    Args:
        rng: Random source.

    Returns:
        The target-range key and the brief sections.
    """
    max_class = rng.choice(UNIVERSITY_CLASSES)
    payload = None
    if rng.random() < 0.7:
        name = rng.choice(sorted(PAYLOAD_ENVELOPES))
        diameter, length = PAYLOAD_ENVELOPES[name]
        mass = round(rng.uniform(*UNIVERSITY_PAYLOAD_KG), 1)
        payload = {
            "kind": "mass",
            "count": 1,
            "mass_kg": mass,
            "mass_rule": "min",
            "min_container_diameter_m": diameter,
            "min_container_length_m": length,
            "description": f"A payload of at least {mass:g} kg in a {name} envelope",
        }
    airframe: dict[str, Any] = {}
    if rng.random() < 0.3:
        airframe["min_body_diameter_m"] = rng.choice((0.075, 0.089, 0.1))
    if rng.random() < 0.2:
        airframe["max_ballast_fraction"] = 0.1
    dual: dict[str, Any]
    if rng.random() < 0.8:
        low, high = rng.choice(DUAL_DEPLOY_DROGUE_MPS)
        dual = {
            "main_max_altitude_m": rng.choice(DUAL_DEPLOY_MAIN_MAX_M),
            "drogue_min_mps": low,
            "drogue_max_mps": high,
        }
    else:
        dual = {"main_min_altitude_m": 152.4}
    if rng.random() < 0.15:
        stability: dict[str, Any] = {"basis": "length_percent", "min": 7.5, "max": 25.0}
    else:
        stability = {"basis": "calibers", "min": rng.choice(STABILITY_MINS_CAL[1:])}
        if rng.random() < 0.5:
            stability["max"] = 6.0
    safety: dict[str, Any] = {
        "stability": stability,
        "min_rail_exit_mps": rng.choice(RAIL_EXIT_SPEEDS_MPS),
        "max_mach": 1.0,
        "max_landing_speed_mps": rng.choice(HIGH_POWER_LANDING_SPEEDS_MPS),
    }
    if rng.random() < 0.5:
        safety["min_thrust_to_weight"] = rng.choice(THRUST_TO_WEIGHT_MINS)
    if rng.random() < 0.2:
        safety["max_drift_m"] = rng.choice((762.0, 1000.0))
    return "university", {
        "units_shown": rng.choice(("ft", "ft", "m")),
        "payload": payload,
        "motors": {"max_total_impulse_ns": IMPULSE_CLASS_MAX_NS[max_class], "max_class": max_class, "max_motors": 1},
        "airframe": airframe,
        "recovery": {"device": "parachute", "every_section_recovered": True, "dual_deploy": dual},
        "safety": safety,
    }


def _club(rng: Random) -> tuple[str, dict[str, Any]]:
    """Sample the parts of a club target-altitude brief.

    Args:
        rng: Random source.

    Returns:
        The target-range key and the brief sections.
    """
    max_class = rng.choice(CLUB_CLASSES)
    high_power = list(IMPULSE_CLASS_MAX_NS).index(max_class) >= list(IMPULSE_CLASS_MAX_NS).index("H")
    motor_rules: dict[str, Any] = {"max_total_impulse_ns": IMPULSE_CLASS_MAX_NS[max_class], "max_class": max_class}
    if rng.random() < 0.6:
        motor_rules["max_motors"] = 1
    recovery: dict[str, Any] = {
        "device": rng.choice(("any", "parachute", "parachute_or_streamer")),
        "every_section_recovered": True,
    }
    if high_power and rng.random() < 0.3:
        recovery = {"device": "parachute", "every_section_recovered": True, "dual_deploy": {}}
    safety: dict[str, Any] = {
        "stability": {"basis": "calibers", "min": 1.0},
        "max_landing_speed_mps": 11.0 if high_power else MODEL_LANDING_SPEED_MPS,
    }
    if high_power or rng.random() < 0.5:
        safety["max_mach"] = 1.0
    if rng.random() < 0.4:
        safety["min_thrust_to_weight"] = 5.0
    if rng.random() < 0.3:
        # A placeholder ceiling; set_target scales it to the target.
        safety["max_apogee_m"] = 1.0
    return "club", {
        "units_shown": "ft",
        "payload": None,
        "motors": motor_rules,
        "airframe": {},
        "recovery": recovery,
        "safety": safety,
    }


def _sporting_code(rng: Random) -> tuple[str, dict[str, Any]]:
    """Sample the parts of a sporting-code precision brief.

    Args:
        rng: Random source.

    Returns:
        The target-range key and the brief sections.
    """
    kind = rng.choice(("standard_payload", "eggs", "eggs", "none"))
    landing = MODEL_LANDING_SPEED_MPS
    payload: dict[str, Any] | None = None
    if kind == "standard_payload":
        payload = {
            "kind": "standard_payload",
            "count": 1,
            "mass_kg": STANDARD_PAYLOAD["mass_kg"],
            "mass_rule": "min",
            "min_container_diameter_m": STANDARD_PAYLOAD["diameter_m"],
            "min_container_length_m": STANDARD_PAYLOAD["length_m"],
            "description": "One standard payload: a sealed sand-filled cylinder of at least 28 g, 17 mm x 60 mm",
        }
    elif kind == "eggs":
        count = rng.choice((1, 2))
        payload = {
            "kind": "eggs",
            "count": count,
            "mass_kg": 0.06,
            "mass_rule": "exact",
            "min_container_diameter_m": HEN_EGG_DIAMETER_M,
            "description": "One raw egg, 57 to 63 g, at most 45 mm diameter"
            if count == 1
            else "Two raw eggs, 57 to 63 g each, at most 45 mm diameter",
        }
        landing = EGG_LANDING_SPEED_MPS
    total = rng.choice(SPORTING_TOTAL_IMPULSE_NS)
    return "sporting_code", {
        "units_shown": "m",
        "payload": payload,
        "motors": {
            "max_total_impulse_ns": total,
            "max_class": "G",
            "max_motor_impulse_ns": SPORTING_MOTOR_IMPULSE_NS,
        },
        "airframe": {"max_liftoff_mass_kg": 1.5},
        "recovery": {
            "device": "parachute" if kind == "eggs" and rng.random() < 0.5 else "any",
            "every_section_recovered": True,
        },
        "safety": {"stability": {"basis": "calibers", "min": 1.0}, "max_landing_speed_mps": landing},
    }


_SECTIONS = {"school_egg": _school_egg, "university": _university, "club": _club, "sporting_code": _sporting_code}


def _weighted(rng: Random, options: tuple[tuple[str, float], ...]) -> str:
    """Pick one option by weight.

    Args:
        rng: Random source.
        options: (option, weight) pairs.

    Returns:
        The chosen option.
    """
    return rng.choices([o for o, _ in options], weights=[w for _, w in options])[0]


def set_target(brief: Brief, target_m: float, rng: Random) -> Brief:
    """Give a brief a target, rewriting its objective for the objective kind.

    Args:
        brief: The brief; not modified.
        target_m: The target in metres, already rounded.
        rng: Random source, for band and declared widths.

    Returns:
        A copy with the objective, any apogee ceiling and the mission set for this target.
    """
    brief = copy.deepcopy(brief)
    units, kind = brief["units_shown"], brief["objective"]["kind"]
    if kind == "band":
        half = rng.uniform(*BAND_HALF_WIDTH)
        low, high = round_target(target_m * (1 - half), units), round_target(target_m * (1 + half), units)
        objective = {
            "kind": "band",
            "shown": f"{_shown(target_m, units)} (valid {_shown(low, units)} to {_shown(high, units)})",
            "target_m": target_m,
            "min_m": low,
            "max_m": high,
        }
    elif kind == "declared":
        half = rng.uniform(*DECLARED_HALF_WIDTH)
        low, high = round_target(target_m * (1 - half), units), round_target(target_m * (1 + half), units)
        objective = {
            "kind": "declared",
            "shown": f"declared target between {_shown(low, units)} and {_shown(high, units)}",
            "min_m": low,
            "max_m": high,
        }
    elif kind == "drawn":
        target_m = _round_to(target_m, DRAW_STEP_M)
        low = max(DRAW_STEP_M, _round_to(target_m * 0.6, DRAW_STEP_M))
        high = _round_to(target_m * 1.4, DRAW_STEP_M)
        objective = {
            "kind": "drawn",
            "shown": f"random target, a multiple of {DRAW_STEP_M:g} m from {low:g} to {high:g} m (frozen at {target_m:g} m)",
            "target_m": target_m,
            "draw_min_m": low,
            "draw_max_m": high,
            "draw_step_m": DRAW_STEP_M,
        }
    else:
        objective = {"kind": "point", "shown": _shown(target_m, units), "target_m": target_m}
    brief["objective"] = objective
    if "max_apogee_m" in brief["safety"]:
        brief["safety"]["max_apogee_m"] = round_target(nominal_target(brief) * 1.8, units)
    brief["mission"] = template_mission(brief)
    return brief


def nominal_target(brief: Brief) -> float:
    """Return the altitude a brief aims at: its target, or the middle of a declared range.

    Args:
        brief: The brief.

    Returns:
        The altitude in metres.
    """
    objective = brief["objective"]
    if "target_m" in objective:
        return float(objective["target_m"])
    return (objective["min_m"] + objective["max_m"]) / 2


def sample_brief(seed: int, index: int, archetype: str | None = None) -> Brief:
    """Sample one generated brief with a provisional target.

    Args:
        seed: Generator seed.
        index: Candidate number within the seed.
        archetype: Force an archetype; default: drawn by the archetype weights.

    Returns:
        A brief that passes validate_brief and renders.

    Raises:
        ValueError: The sampled brief breaks the brief format (a generator bug).
    """
    # String seeds hash with SHA-512, so the draw does not depend on PYTHONHASHSEED.
    rng = Random(f"{GENERATOR_VERSION}:{seed}:{index}")
    if archetype is None:
        archetype = _weighted(rng, tuple((name, spec[1]) for name, spec in ARCHETYPES.items()))
    family, _, title = ARCHETYPES[archetype]
    range_key, sections = _SECTIONS[archetype](rng)
    brief_id = generated_id(seed, index)
    low, high = TARGET_RANGE_M[range_key]
    target = round_target(math.exp(rng.uniform(math.log(low), math.log(high))), sections["units_shown"])
    winds = rng.choice(WIND_SETS_MPS)
    brief: Brief = {
        "brief_id": brief_id,
        "title": title,
        "family": family,
        "tier": GENERATED_TIER,
        "source": {
            "contest": f"Generated ({archetype})",
            "edition": f"{GENERATOR_VERSION} seed {seed}",
            "url": "generated",
            "sections": "-",
            "verification": "unverified",
        },
        "units_shown": sections["units_shown"],
        "mission": "",
        "objective": {"kind": _weighted(rng, OBJECTIVE_MIX[archetype]), "shown": "", "target_m": target},
        "payload": sections["payload"],
        "motors": {**sections["motors"], "max_stages": 1, "boosters_allowed": False, "all_ignite_at_launch": True},
        "airframe": sections["airframe"],
        "recovery": sections["recovery"],
        "safety": sections["safety"],
        "launch": {
            "rod_length_m": rng.choice(RAILS_M[range_key]),
            "rod_angle_deg": rng.choice(RAIL_TILTS_DEG[range_key]),
            "into_wind": True,
            "site_altitude_m": rng.choice(SITE_ALTITUDES_M),
            "latitude_deg": 40.0,
            "conditions": [{"id": f"wind-{i + 1}", "wind_speed_mps": round(w, 4)} for i, w in enumerate(winds)],
        },
        "permissions": [],
        "benchmark_defaults": ["launch.into_wind", "launch.latitude_deg", "launch.conditions"],
        "not_modelled": [],
        "notes": f"Generated by openrocket_env.briefs.generate ({GENERATOR_VERSION}, seed {seed}, index {index}, "
        f"archetype {archetype}, target range {range_key}).",
    }
    brief = set_target(brief, target, rng)
    errors = validate_brief(brief)
    if errors:
        raise ValueError(f"{brief_id}: " + "; ".join(errors))
    render_prompt(brief)
    return brief


def target_range(brief: Brief) -> tuple[float, float]:
    """Return the archetype target range a generated brief's target must stay inside.

    Args:
        brief: A generated brief.

    Returns:
        (low, high) in metres.
    """
    key = re.search(r"target range (\S+)\)", brief["notes"])
    if key is None:
        raise ValueError(f"{brief['brief_id']}: not a generated brief.")
    return TARGET_RANGE_M[key.group(1)]


def target_from_probes(brief: Brief, apogees_m: list[float], rng: Random) -> float | None:
    """Pick a reachable target from the apogees of probe flights that passed every legal check.

    Args:
        brief: The generated brief.
        apogees_m: Mean apogees of legal probe flights.
        rng: Random source.

    Returns:
        A rounded target inside the archetype range, or None when no probe allows one.
    """
    low, high = target_range(brief)
    options = []
    for apogee in apogees_m:
        lo = max(low, apogee * 0.55)
        hi = min(high, apogee * 0.95)
        if lo < hi:
            options.append((lo, hi))
    if not options:
        return None
    lo, hi = rng.choice(options)
    return round_target(math.exp(rng.uniform(math.log(lo), math.log(hi))), brief["units_shown"])


def template_mission(brief: Brief) -> str:
    """Write the mission sentence from the brief's fields, stating only what is checked or scored.

    Args:
        brief: The brief.

    Returns:
        One or two sentences.
    """
    units = brief["units_shown"]
    payload = brief["payload"]
    objective = brief["objective"]
    if objective["kind"] == "declared":
        goal = (
            f"Fly a single-stage rocket to an apogee you declare in advance, between "
            f"{_shown(objective['min_m'], units)} and {_shown(objective['max_m'], units)}"
        )
    elif objective["kind"] == "drawn":
        goal = (
            "Fly a single-stage rocket to a target altitude drawn just before launch "
            f"(frozen here at {_shown(objective['target_m'], units)})"
        )
    else:
        goal = f"Fly a single-stage rocket as close as possible to {_shown(objective['target_m'], units)}"
    if payload is not None:
        goal += f", carrying {payload['description'][0].lower()}{payload['description'][1:]}"
    recovery = brief["recovery"]
    if "dual_deploy" in recovery:
        down = "Recover every section with a drogue at apogee and a main parachute lower down."
    elif recovery["device"] == "parachute":
        down = "Bring every part down under parachute."
    else:
        down = "Recover every part that separates."
    return f"{goal}. {down}"


def mission_problems(brief: Brief, mission: str) -> list[str]:
    """Check a mission sentence against the brief it describes.

    The mission must state the altitude goal. It may restate the brief's other numbers but may not change
    them, and may not add a requirement the environment does not check or score.

    Args:
        brief: The brief.
        mission: Proposed mission text.

    Returns:
        Problems found; empty when the mission is acceptable.
    """
    problems = []
    if not mission.strip():
        problems.append("the mission is empty")
    problems.extend(f"mentions an unscored requirement: {m.group(0)!r}" for m in _UNSCORED.finditer(mission))
    allowed = set(_NUMBER.findall(render_prompt({**brief, "mission": ""}))) | set(_NUMBER.findall(brief["mission"]))
    # Small counts (fin sets, eggs, sections) may be written as digits.
    allowed = {a.replace(",", "") for a in allowed} | {"1", "2", "3", "4"}
    problems.extend(
        f"states a number the brief does not: {number}"
        for number in _NUMBER.findall(mission)
        if number.replace(",", "") not in allowed
    )
    objective, units = brief["objective"], brief["units_shown"]
    stated = {float(n.replace(",", "")) for n in _NUMBER.findall(mission)}
    keys = ("min_m", "max_m") if objective["kind"] == "declared" else ("target_m",)
    goals = [_shown(objective[key], units) for key in keys]
    problems.extend(
        f"does not state the altitude goal {goal}"
        for goal in goals
        if float(goal.split()[0].replace(",", "")) not in stated
    )
    if brief["payload"] is None and _PAYLOAD.search(mission):
        problems.append("mentions a payload, which the brief does not")
    return problems


def _impulse_cap(brief: Brief) -> float | None:
    """Return a brief's total impulse cap, from its explicit cap or its class.

    Args:
        brief: The brief.

    Returns:
        The cap in N s, or None when the brief has none.
    """
    rules = brief["motors"]
    if "max_total_impulse_ns" in rules:
        return float(rules["max_total_impulse_ns"])
    if "max_class" in rules:
        return IMPULSE_CLASS_MAX_NS[rules["max_class"]]
    return None


def _close(a: float | None, b: float | None, fraction: float) -> bool:
    """Check whether two optional values are within a fraction of each other (both missing counts).

    Args:
        a: First value.
        b: Second value.
        fraction: Allowed relative difference.

    Returns:
        Whether they match.
    """
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= fraction * max(abs(a), abs(b))


def too_close(brief: Brief, tier1: list[Brief]) -> str | None:
    """Find a tier 1 brief a generated brief is too close to.

    Close means the same family, objective kind and payload, a target within 10% and a total impulse cap
    within 10% (or neither brief capped).

    Args:
        brief: A generated brief.
        tier1: The tier 1 briefs.

    Returns:
        The tier 1 brief ID it is too close to, or None.
    """

    def payload_key(b: Brief) -> tuple[str, int] | None:
        """Return a payload's kind and count."""
        return None if b["payload"] is None else (b["payload"]["kind"], b["payload"]["count"])

    for other in tier1:
        if (
            other["family"] == brief["family"]
            and other["objective"]["kind"] == brief["objective"]["kind"]
            and payload_key(other) == payload_key(brief)
            and _close(nominal_target(other), nominal_target(brief), DECONTAMINATION_TARGET_FRACTION)
            and _close(_impulse_cap(other), _impulse_cap(brief), DECONTAMINATION_IMPULSE_FRACTION)
        ):
            return other["brief_id"]
    return None
