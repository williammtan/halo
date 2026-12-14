"""Check a design and its flights against every limit in a competition brief."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from openrocket_env.briefs.schema import Brief
from openrocket_env.constants.briefs import IMPULSE_CLASS_MAX_NS
from openrocket_env.design.inspect import DesignFacts
from openrocket_env.design.parse import DesignSummary
from openrocket_env.flight.measure import FlightMetrics

PAYLOAD_EXACT_TOLERANCE = 0.02
_CLASS_ORDER = list(IMPULSE_CLASS_MAX_NS)


@dataclass
class CheckResult:
    """One rule applied to the design or to one flight."""

    check_id: str
    category: str
    passed: bool
    value: Any
    limit: Any
    unit: str
    brief_field: str
    source: str
    condition: str | None = None
    detail: str | None = None

    def record(self) -> dict[str, Any]:
        """Convert the result to plain JSON data.

        Returns:
            The result as a dictionary.
        """
        return asdict(self)


class _Checker:
    """Collect results for one design against one brief."""

    def __init__(self, brief: Brief) -> None:
        """Start an empty result list.

        Args:
            brief: The brief being checked.
        """
        self.brief = brief
        self.defaults = set(brief["benchmark_defaults"])
        self.results: list[CheckResult] = []

    def add(
        self,
        check_id: str,
        category: str,
        passed: bool,
        value: Any,
        limit: Any,
        unit: str,
        brief_field: str,
        condition: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Record one result, marking whether its limit is a rule or a benchmark default.

        Args:
            check_id: Stable check name.
            category: "legal", "recovery", "safety" or "flight".
            passed: Whether the design passed.
            value: Measured value.
            limit: The limit applied.
            unit: Unit of value and limit.
            brief_field: Dotted path of the limit in the brief.
            condition: Condition ID for flight checks.
            detail: Extra explanation.
        """
        source = "benchmark_default" if any(brief_field.startswith(d) for d in self.defaults) else "rule"
        rounded = round(value, 6) if isinstance(value, float) else value
        self.results.append(
            CheckResult(check_id, category, passed, rounded, limit, unit, brief_field, source, condition, detail)
        )


def _maximum(
    checker: _Checker,
    check_id: str,
    category: str,
    value: float | None,
    limit: float,
    unit: str,
    brief_field: str,
    condition: str | None = None,
) -> None:
    """Record an at-most check; a missing measurement fails.

    Args:
        checker: Result collector.
        check_id: Stable check name.
        category: Check category.
        value: Measured value, or None if missing.
        limit: Upper limit.
        unit: Unit.
        brief_field: Dotted path of the limit.
        condition: Condition ID for flight checks.
    """
    checker.add(
        check_id,
        category,
        value is not None and value <= limit,
        value,
        f"<= {limit:g}",
        unit,
        brief_field,
        condition,
        None if value is not None else "not measured",
    )


def _minimum(
    checker: _Checker,
    check_id: str,
    category: str,
    value: float | None,
    limit: float,
    unit: str,
    brief_field: str,
    condition: str | None = None,
) -> None:
    """Record an at-least check; a missing measurement fails.

    Args:
        checker: Result collector.
        check_id: Stable check name.
        category: Check category.
        value: Measured value, or None if missing.
        limit: Lower limit.
        unit: Unit.
        brief_field: Dotted path of the limit.
        condition: Condition ID for flight checks.
    """
    checker.add(
        check_id,
        category,
        value is not None and value >= limit,
        value,
        f">= {limit:g}",
        unit,
        brief_field,
        condition,
        None if value is not None else "not measured",
    )


def _motor_checks(c: _Checker, summary: DesignSummary) -> None:
    """Check motor count, class, impulse, diameter, allowed list, staging, and ignition.

    Args:
        c: Result collector.
        summary: Facts from the validator.
    """
    motors = c.brief["motors"]
    c.add("has_motor", "legal", bool(summary.motors), len(summary.motors), ">= 1", "mounts", "motors")
    total = sum(m.copies * m.total_impulse_ns for m in summary.motors)
    if "max_total_impulse_ns" in motors:
        _maximum(
            c, "total_impulse", "legal", total, motors["max_total_impulse_ns"], "N·s", "motors.max_total_impulse_ns"
        )
    if "max_motor_impulse_ns" in motors:
        worst = max((m.total_impulse_ns for m in summary.motors), default=0.0)
        _maximum(
            c, "motor_impulse", "legal", worst, motors["max_motor_impulse_ns"], "N·s", "motors.max_motor_impulse_ns"
        )
    if "max_class" in motors:
        classes = sorted(
            {m.impulse_class for m in summary.motors}, key=lambda k: _CLASS_ORDER.index(k) if k in _CLASS_ORDER else 99
        )
        limit_index = _CLASS_ORDER.index(motors["max_class"])
        ok = all(k in _CLASS_ORDER and _CLASS_ORDER.index(k) <= limit_index for k in classes)
        c.add("motor_class", "legal", ok, classes, f"<= {motors['max_class']}", "class", "motors.max_class")
    if "allowed" in motors:
        allowed = {(m["manufacturer"], m["designation"]) for m in motors["allowed"]}
        bad = [
            f"{m.manufacturer} {m.designation}"
            for m in summary.motors
            if (m.manufacturer, m.designation) not in allowed
        ]
        c.add(
            "motor_allowed",
            "legal",
            not bad,
            bad or "all allowed",
            sorted(f"{a} {b}" for a, b in allowed),
            "",
            "motors.allowed",
        )
    if "diameter_m" in motors:
        bad = [
            m.diameter_m for m in summary.motors if not math.isclose(m.diameter_m, motors["diameter_m"], abs_tol=5e-4)
        ]
        c.add(
            "motor_diameter",
            "legal",
            not bad,
            bad or motors["diameter_m"],
            motors["diameter_m"],
            "m",
            "motors.diameter_m",
        )
    if "max_motors" in motors:
        _maximum(
            c,
            "motor_count",
            "legal",
            float(sum(m.copies for m in summary.motors)),
            motors["max_motors"],
            "motors",
            "motors.max_motors",
        )
    _maximum(
        c, "stage_count", "legal", float(summary.axial_stages), motors["max_stages"], "stages", "motors.max_stages"
    )
    if not motors["boosters_allowed"]:
        c.add(
            "no_boosters",
            "legal",
            summary.booster_sets == 0,
            summary.booster_sets,
            0,
            "booster sets",
            "motors.boosters_allowed",
        )
    if motors["all_ignite_at_launch"]:
        bottom = summary.axial_stages - 1
        late = [
            m.path
            for m in summary.motors
            if not (
                m.ignition_event == "launch"
                or (m.ignition_event == "automatic" and (m.in_booster or m.stage_index == bottom))
            )
        ]
        c.add(
            "ground_ignition",
            "legal",
            not late,
            late or "all at launch",
            "all motors light at launch",
            "",
            "motors.all_ignite_at_launch",
        )


def _airframe_checks(c: _Checker, facts: DesignFacts, liftoff_mass: float | None) -> None:
    """Check mass, length, diameters, ballast, and the two-diameter rule.

    Args:
        c: Result collector.
        facts: Static design facts.
        liftoff_mass: Liftoff mass from the first flight, or None.
    """
    airframe = c.brief["airframe"]
    if "max_liftoff_mass_kg" in airframe:
        _maximum(
            c,
            "liftoff_mass",
            "legal",
            liftoff_mass,
            airframe["max_liftoff_mass_kg"],
            "kg",
            "airframe.max_liftoff_mass_kg",
        )
    if "min_liftoff_mass_kg" in airframe:
        _minimum(
            c,
            "liftoff_mass_min",
            "legal",
            liftoff_mass,
            airframe["min_liftoff_mass_kg"],
            "kg",
            "airframe.min_liftoff_mass_kg",
        )
    if "min_length_m" in airframe:
        _minimum(c, "length_min", "legal", facts.length_m, airframe["min_length_m"], "m", "airframe.min_length_m")
    if "max_length_m" in airframe:
        _maximum(c, "length_max", "legal", facts.length_m, airframe["max_length_m"], "m", "airframe.max_length_m")
    if "min_body_diameter_m" in airframe:
        smallest = min((d for d, _ in facts.body_tubes), default=None)
        _minimum(
            c, "body_diameter", "legal", smallest, airframe["min_body_diameter_m"], "m", "airframe.min_body_diameter_m"
        )
    if "min_length_to_diameter" in airframe:
        ratio = facts.length_m / facts.max_body_diameter_m if facts.max_body_diameter_m else None
        _minimum(
            c,
            "length_to_diameter",
            "legal",
            ratio,
            airframe["min_length_to_diameter"],
            "",
            "airframe.min_length_to_diameter",
        )
    if "max_ballast_fraction" in airframe and liftoff_mass:
        fraction = facts.ballast_kg / max(liftoff_mass - facts.ballast_kg, 1e-9)
        _maximum(
            c,
            "ballast_fraction",
            "legal",
            fraction,
            airframe["max_ballast_fraction"],
            "",
            "airframe.max_ballast_fraction",
        )
    if "two_diameters" in airframe:
        rule = airframe["two_diameters"]
        large = [
            d
            for d, length in facts.body_tubes
            if d >= rule["min_large_diameter_m"] and length >= rule["min_large_length_m"]
        ]
        ok = any(abs(d - other) >= rule["min_difference_m"] for d in large for other, _ in facts.body_tubes)
        c.add("two_diameters", "legal", ok, facts.body_tubes, rule, "m", "airframe.two_diameters")


def _payload_checks(c: _Checker, facts: DesignFacts) -> None:
    """Check payload mass, containment, and container size.

    Args:
        c: Result collector.
        facts: Static design facts.
    """
    payload = c.brief["payload"]
    if payload is None:
        return
    required = payload["count"] * payload["mass_kg"]
    carried = sum(p.mass_kg for p in facts.payloads)
    if payload["mass_rule"] == "exact":
        ok = bool(facts.payloads) and math.isclose(carried, required, rel_tol=PAYLOAD_EXACT_TOLERANCE)
        c.add(
            "payload_mass",
            "legal",
            ok,
            carried,
            f"{required:g} ± {PAYLOAD_EXACT_TOLERANCE:.0%}",
            "kg",
            "payload.mass_kg",
            detail='mass_component parts with mass_type "payload"',
        )
    else:
        _minimum(c, "payload_mass", "legal", carried if facts.payloads else None, required, "kg", "payload.mass_kg")
    outside = [p.path for p in facts.payloads if not p.inside_parent]
    c.add(
        "payload_enclosed",
        "legal",
        bool(facts.payloads) and not outside,
        outside or "enclosed",
        "inside a hollow airframe part",
        "",
        "payload",
    )
    # A container rule sizes the part that holds the payload, so it fits the largest payload the rules
    # allow; the payload's own packed size is what this design happens to model.
    if "min_container_diameter_m" in payload:
        bores = [p.parent_inner_diameter_m for p in facts.payloads]
        smallest = None if not bores or None in bores else min(b for b in bores if b is not None)
        _minimum(
            c,
            "payload_container_diameter",
            "legal",
            smallest,
            payload["min_container_diameter_m"],
            "m",
            "payload.min_container_diameter_m",
        )
    if "min_container_length_m" in payload:
        shortest = min((p.parent_length_m for p in facts.payloads), default=None)
        _minimum(
            c,
            "payload_container_length",
            "legal",
            shortest,
            payload["min_container_length_m"],
            "m",
            "payload.min_container_length_m",
        )


def _recovery_static(c: _Checker, summary: DesignSummary, facts: DesignFacts, design: dict[str, Any]) -> None:
    """Check that recovery devices exist, are of an allowed type, and cover every stage.

    Args:
        c: Result collector.
        summary: Facts from the validator.
        facts: Static design facts.
        design: The validated submission.
    """
    recovery = c.brief["recovery"]
    c.add(
        "has_recovery",
        "recovery",
        bool(summary.recovery_paths),
        len(summary.recovery_paths),
        ">= 1",
        "devices",
        "recovery.device",
    )
    if recovery["device"] == "parachute":
        streamers = [p for p in summary.recovery_paths if _kind_at(design, p) == "streamer"]
        c.add(
            "parachute_only",
            "recovery",
            not streamers,
            streamers or "parachutes only",
            "parachutes",
            "",
            "recovery.device",
        )
    if recovery["every_section_recovered"]:
        missing = [i for i in range(facts.stage_count) if facts.recovery_by_stage.get(i, 0) == 0]
        c.add(
            "every_stage_recovery",
            "recovery",
            not missing,
            missing or "all stages",
            "a device in every stage",
            "stage",
            "recovery.every_section_recovered",
        )


def _kind_at(design: dict[str, Any], path: str) -> str | None:
    """Find the component type at a JSON path.

    Args:
        design: The validated submission.
        path: JSON path such as "rocket.children[0].children[1]".

    Returns:
        The node's type, or None.
    """
    node: Any = design["rocket"]
    for part in path.split(".children[")[1:]:
        node = node["children"][int(part.rstrip("]"))]
    return node.get("type")


def _flight_checks(c: _Checker, flight: FlightMetrics) -> None:
    """Check one flight against the safety and recovery limits.

    Args:
        c: Result collector.
        flight: Measurements of one condition.
    """
    cid = flight.condition_id
    c.add(
        "flight_completed",
        "flight",
        flight.status == "completed",
        flight.status,
        "completed",
        "",
        "launch.conditions",
        cid,
        flight.error,
    )
    if flight.status not in ("completed", "timeout"):
        return
    safety = c.brief["safety"]
    stability = safety["stability"]
    suffix, unit = ("cal", "cal") if stability["basis"] == "calibers" else ("pct", "% length")
    _minimum(
        c,
        "stability_min",
        "safety",
        getattr(flight, f"stability_min_{suffix}"),
        stability["min"],
        unit,
        "safety.stability.min",
        cid,
    )
    if "max" in stability:
        _maximum(
            c,
            "stability_max",
            "safety",
            getattr(flight, f"stability_max_{suffix}"),
            stability["max"],
            unit,
            "safety.stability.max",
            cid,
        )
    if "max_at_rail_exit" in stability:
        _maximum(
            c,
            "stability_rail_exit",
            "safety",
            getattr(flight, f"stability_rail_exit_{suffix}"),
            stability["max_at_rail_exit"],
            unit,
            "safety.stability.max_at_rail_exit",
            cid,
        )
    if "min_rail_exit_mps" in safety:
        _minimum(
            c,
            "rail_exit_speed",
            "safety",
            flight.rail_exit_speed_mps,
            safety["min_rail_exit_mps"],
            "m/s",
            "safety.min_rail_exit_mps",
            cid,
        )
    if "min_thrust_to_weight" in safety:
        _minimum(
            c,
            "thrust_to_weight",
            "safety",
            flight.thrust_to_weight,
            safety["min_thrust_to_weight"],
            "",
            "safety.min_thrust_to_weight",
            cid,
        )
    if "max_mach" in safety:
        _maximum(c, "max_mach", "safety", flight.max_mach, safety["max_mach"], "Mach", "safety.max_mach", cid)
    if "max_apogee_m" in safety:
        _maximum(c, "max_apogee", "safety", flight.apogee_m, safety["max_apogee_m"], "m", "safety.max_apogee_m", cid)
    per_branch = (
        ("max_landing_speed_mps", "landing_speed", "landing_speed_mps", "m/s"),
        ("max_landing_energy_j", "landing_energy", "landing_energy_j", "J"),
        ("max_descent_time_s", "descent_time", "descent_time_s", "s"),
        ("max_drift_m", "drift", "drift_m", "m"),
    )
    for key, check_id, attribute, unit in per_branch:
        if key in safety:
            values = [getattr(b, attribute) for b in flight.branches]
            worst = None if any(v is None for v in values) else max(values, default=None)
            _maximum(c, check_id, "safety", worst, safety[key], unit, f"safety.{key}", cid)
    recovery = c.brief["recovery"]
    branches = flight.branches if recovery["every_section_recovered"] else flight.branches[:1]
    undeployed = [b.name for b in branches if not b.deployments]
    c.add(
        "recovery_deployed",
        "recovery",
        not undeployed,
        undeployed or "deployed",
        "every recovered part deploys",
        "",
        "recovery",
        cid,
    )
    if "dual_deploy" in recovery:
        rule = recovery["dual_deploy"]
        main = flight.branches[0]
        c.add(
            "dual_deploy_events",
            "recovery",
            len(main.deployments) >= 2,
            len(main.deployments),
            ">= 2",
            "deployments",
            "recovery.dual_deploy",
            cid,
        )
        if "main_max_altitude_m" in rule:
            _maximum(
                c,
                "main_altitude_max",
                "recovery",
                main.main_deploy_altitude_m if len(main.deployments) >= 2 else None,
                rule["main_max_altitude_m"],
                "m",
                "recovery.dual_deploy.main_max_altitude_m",
                cid,
            )
        if "main_min_altitude_m" in rule:
            _minimum(
                c,
                "main_altitude_min",
                "recovery",
                main.main_deploy_altitude_m if len(main.deployments) >= 2 else None,
                rule["main_min_altitude_m"],
                "m",
                "recovery.dual_deploy.main_min_altitude_m",
                cid,
            )
        if "drogue_max_mps" in rule:
            _maximum(
                c,
                "drogue_speed_max",
                "recovery",
                main.drogue_descent_mps,
                rule["drogue_max_mps"],
                "m/s",
                "recovery.dual_deploy.drogue_max_mps",
                cid,
            )
        if "drogue_min_mps" in rule:
            _minimum(
                c,
                "drogue_speed_min",
                "recovery",
                main.drogue_descent_mps,
                rule["drogue_min_mps"],
                "m/s",
                "recovery.dual_deploy.drogue_min_mps",
                cid,
            )


def check_design(
    brief: Brief, design: dict[str, Any], summary: DesignSummary, facts: DesignFacts, flights: list[FlightMetrics]
) -> list[CheckResult]:
    """Apply every rule in a brief to a built and flown design.

    Args:
        brief: The brief.
        design: The validated submission.
        summary: Facts from the validator.
        facts: Static facts from the built design.
        flights: One measurement record per brief condition.

    Returns:
        Every check result: legal and recovery checks once, flight checks per condition.
    """
    c = _Checker(brief)
    objective = brief["objective"]
    if objective["kind"] == "declared":
        declared = summary.declared_target_m
        ok = declared is not None and objective["min_m"] <= declared <= objective["max_m"]
        c.add("declared_target", "legal", ok, declared, [objective["min_m"], objective["max_m"]], "m", "objective")
    elif summary.declared_target_m is not None:
        c.add("declared_target", "legal", False, summary.declared_target_m, "not used by this brief", "m", "objective")
    _motor_checks(c, summary)
    _airframe_checks(c, facts, flights[0].liftoff_mass_kg if flights else None)
    _payload_checks(c, facts)
    _recovery_static(c, summary, facts, design)
    for flight in flights:
        _flight_checks(c, flight)
    return c.results


def static_checks(brief: Brief, summary: DesignSummary) -> list[CheckResult]:
    """Apply the brief rules that need neither OpenRocket nor a flight.

    Args:
        brief: The brief.
        summary: Facts from the validator.

    Returns:
        The motor, staging, and declared-target results.
    """
    c = _Checker(brief)
    objective = brief["objective"]
    if objective["kind"] == "declared":
        declared = summary.declared_target_m
        ok = declared is not None and objective["min_m"] <= declared <= objective["max_m"]
        c.add("declared_target", "legal", ok, declared, [objective["min_m"], objective["max_m"]], "m", "objective")
    elif summary.declared_target_m is not None:
        # The grader refuses a declaration this brief does not use, so the validator reports it too.
        c.add("declared_target", "legal", False, summary.declared_target_m, "not used by this brief", "m", "objective")
    _motor_checks(c, summary)
    return c.results
