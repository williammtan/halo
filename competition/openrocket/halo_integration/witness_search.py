"""Search for a witness design that proves each brief can be solved, and save it.

A witness passes every check in every condition of its brief with high Quality. The search fills a
parameterised template (a single stage, with a payload bay, a second diameter, or dual deploy when
the brief needs them), probes the brief's motors, and tunes the template with CMA-ES. A brief
without a witness is not proven solvable; the search budget, not physics, may be the reason.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from argparse import ArgumentParser
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from openrocket_env.briefs.load import get_brief, list_briefs
from openrocket_env.briefs.schema import Brief
from openrocket_env.competition import evaluate
from openrocket_env.constants.briefs import IMPULSE_CLASS_MAX_NS, SOLVED_QUALITY, TIER1_BRIEFS_DIR, TIER1_WITNESS_DIR
from openrocket_env.constants.simulation import DEFAULT_APP
from openrocket_env.design.catalog import matching_curves, motors
from openrocket_env.simulator import open_worker

try:
    import cma
except ImportError:
    cma = None

# A witness must be Solved (Quality >= 0.85). The search keeps improving until STOP_QUALITY, because
# small rockets fly measurably lower at 8 m/s than at 2 m/s, which caps Quality below 1.
ACCEPT_QUALITY = SOLVED_QUALITY
STOP_QUALITY = 0.97
PROBES = 40
MOTORS_TRIED = 5
# A lean, stable starting design: small diameter, short body, generous fins, no ballast.
PROBE = (0.25, 0.2, 0.4, 0.6, 0.6, 0.5, 0.3, 0.0, 0.3, 0.5, 0.5)
PARAMETERS = (
    "body_diameter",
    "body_length",
    "nose_length",
    "fin_root",
    "fin_span",
    "fin_tip",
    "fin_sweep",
    "ballast",
    "chute",
    "drogue",
    "main_altitude",
)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


@dataclass(frozen=True)
class Motor:
    """One thrust curve the brief allows."""

    manufacturer: str
    designation: str
    digest: str
    diameter_m: float
    length_m: float
    total_impulse_ns: float
    launch_mass_kg: float
    delay: float | str


class Probe(NamedTuple):
    """One flight of the lean starting design on one motor."""

    motor: Motor
    apogee_m: float
    legal: bool
    status: str


def candidate_motors(brief: Brief) -> list[Motor]:
    """List every thrust curve that satisfies the brief's static motor rules, by total impulse.

    Args:
        brief: The brief.

    Returns:
        Allowed curves sorted by total impulse.
    """
    rules = brief["motors"]
    classes = list(IMPULSE_CLASS_MAX_NS)
    if "allowed" in rules:
        pairs = [pair for a in rules["allowed"] for pair in matching_curves(a["manufacturer"], a["designation"])]
    else:
        pairs = [(m, c) for m in motors()["motors"] for c in m["curves"]]
    found = []
    for motor_set, curve in pairs:
        impulse = curve["total_impulse_ns"] or 0.0
        if "max_class" in rules and (
            motor_set["impulse_class"] not in classes
            or classes.index(motor_set["impulse_class"]) > classes.index(rules["max_class"])
        ):
            continue
        for key in ("max_total_impulse_ns", "max_motor_impulse_ns"):
            if key in rules and impulse > rules[key]:
                break
        else:
            if "diameter_m" in rules and abs(motor_set["diameter_m"] - rules["diameter_m"]) > 5e-4:
                continue
            delays = curve["delays"]
            if not delays or not curve["launch_mass_kg"]:
                continue
            delay = "plugged" if "plugged" in delays else max(d for d in delays if d != "plugged")
            found.append(
                Motor(
                    motor_set["manufacturer"],
                    motor_set["designation"],
                    curve["digest"],
                    motor_set["diameter_m"],
                    motor_set["length_m"],
                    impulse,
                    curve["launch_mass_kg"],
                    delay,
                )
            )
    return sorted(found, key=lambda m: m.total_impulse_ns)


def _span(unit: float, low: float, high: float) -> float:
    """Map a unit value to a range, clamping it first.

    Args:
        unit: Value from the optimiser.
        low: Range start.
        high: Range end.

    Returns:
        The mapped value.
    """
    return low + min(1.0, max(0.0, unit)) * (high - low)


def make_design(brief: Brief, motor: Motor, x: Sequence[float]) -> dict[str, Any]:
    """Fill the template for a brief and motor from optimiser values in [0, 1].

    Args:
        brief: The brief.
        motor: The chosen thrust curve.
        x: One value per name in PARAMETERS.

    Returns:
        A design submission.
    """
    p = dict(zip(PARAMETERS, x, strict=True))
    high_power = motor.total_impulse_ns > 160.0
    tube_material, fin_material = ("Fiberglass", "Fiberglass") if high_power else ("Cardboard", "Balsa")
    wall = 0.0015 if high_power else 0.0005
    payload = brief["payload"]
    airframe = brief["airframe"]
    container = payload.get("min_container_diameter_m", 0.0) if payload else 0.0
    smallest = max(motor.diameter_m + 0.008, container + 2 * wall + 0.004, airframe.get("min_body_diameter_m", 0.0))
    two = airframe.get("two_diameters")
    diameter = _span(p["body_diameter"], smallest, max(smallest * 2.2, smallest + 0.04))
    nose_length = _span(p["nose_length"], 2.0, 5.0) * diameter
    body_length = _span(p["body_length"], 8.0, 22.0) * diameter + motor.length_m
    need_length = airframe.get("min_length_m", 0.0)
    if "min_length_to_diameter" in airframe:
        need_length = max(need_length, airframe["min_length_to_diameter"] * diameter * 1.05)
    body_length = max(body_length, need_length - nose_length + 0.01)
    tubes: list[dict[str, Any]] = []
    main_children: list[dict[str, Any]] = []
    payload_parent = main_children
    if two:
        upper = max(two["min_large_diameter_m"], diameter + two["min_difference_m"] + 0.001)
        bay: dict[str, Any] = {
            "type": "body_tube",
            "name": "Payload bay",
            "length_m": max(two["min_large_length_m"] + 0.01, 0.32),
            "outer_diameter_m": upper,
            "wall_thickness_m": wall,
            "material": tube_material,
            "children": [],
        }
        tubes += [
            bay,
            {
                "type": "transition",
                "name": "Reducer",
                "shape": "conical",
                "length_m": 0.05,
                "fore_diameter_m": "auto",
                "aft_diameter_m": "auto",
                "wall_thickness_m": 0.002,
                "material": "Polystyrene",
            },
        ]
        payload_parent = bay["children"]
        body_length = max(
            body_length - bay["length_m"], motor.length_m + 0.1, need_length - nose_length - bay["length_m"] - 0.04
        )
        nose_diameter: float | str = upper
    else:
        nose_diameter = diameter
    estimated_mass = 0.05 + 3.0 * motor.launch_mass_kg + (payload["count"] * payload["mass_kg"] if payload else 0.0)
    if payload:
        total = payload["count"] * payload["mass_kg"]
        packed = max(container, 0.6 * (nose_diameter if isinstance(nose_diameter, float) else diameter) - 0.002)
        payload_parent.append(
            {
                "type": "mass_component",
                "name": "Payload",
                "mass_type": "payload",
                "mass_kg": round(total, 6),
                "packed_diameter_m": packed,
                "packed_length_m": max(payload.get("min_container_length_m", 0.0), 0.06 * payload["count"]),
                "position": {"from": "top", "offset_m": 0.01},
            }
        )
    ballast = _span(p["ballast"], 0.0, 0.6 * estimated_mass)
    if ballast > 1e-4:
        (payload_parent if two else main_children).append(
            {
                "type": "mass_component",
                "name": "Ballast",
                "mass_type": "masscomponent",
                "mass_kg": round(ballast, 5),
                # An automatic packed diameter makes OpenRocket recompute the packed length, so give both.
                "packed_diameter_m": round(0.5 * diameter, 5),
                "packed_length_m": 0.02,
                "position": {"from": "top", "offset_m": 0.0},
            }
        )
    root = _span(p["fin_root"], 0.8, 2.6) * diameter
    fins = {
        "type": "trapezoidal_fin_set",
        "name": "Fins",
        "fin_count": 4 if high_power else 3,
        "root_chord_m": root,
        "tip_chord_m": _span(p["fin_tip"], 0.25, 1.0) * root,
        "height_m": _span(p["fin_span"], 0.6, 2.2) * diameter,
        "sweep_m": _span(p["fin_sweep"], 0.0, 1.0) * root,
        "thickness_m": 0.004 if high_power else 0.0024,
        "cross_section": "rounded",
        "material": fin_material,
        "position": {"from": "bottom", "offset_m": 0.0},
    }
    mount = {
        "type": "inner_tube",
        "name": "Motor mount",
        "length_m": motor.length_m + 0.01,
        "outer_diameter_m": motor.diameter_m + 0.002,
        "wall_thickness_m": 0.0008,
        "material": "Kraft phenolic" if not high_power else "Fiberglass",
        "position": {"from": "bottom", "offset_m": 0.0},
        "motor_mount": {
            "overhang_m": 0.005,
            "motor": {"manufacturer": motor.manufacturer, "designation": motor.designation, "digest": motor.digest},
            "ejection_delay_s": motor.delay,
            "ignition": {"event": "automatic"},
        },
    }
    rings = {
        "type": "centering_ring",
        "name": "Rings",
        "length_m": 0.004,
        "outer_diameter_m": "auto",
        "inner_diameter_m": "auto",
        "material": "Plywood (birch)",
        "position": {"from": "bottom", "offset_m": -0.005},
        "instances": {"count": 2, "separation_m": max(0.02, motor.length_m - 0.02)},
    }
    recovery: list[dict[str, Any]] = []
    dual = brief["recovery"].get("dual_deploy")
    surface = "Ripstop nylon"
    if dual is not None or "max_drift_m" in brief["safety"] or "max_descent_time_s" in brief["safety"]:
        rule = dual or {}
        low = rule.get("main_min_altitude_m", 150.0)
        high = rule.get("main_max_altitude_m", max(low + 50.0, 300.0))
        recovery.append(
            {
                "type": "parachute",
                "name": "Drogue",
                "diameter_m": _span(p["drogue"], 0.15, 1.2) * max(1.0, diameter / 0.1),
                "material": surface,
                "packed_length_m": 0.05,
                "packed_diameter_m": "auto",
                "position": {"from": "top", "offset_m": 0.05},
                "deploy": {"event": "apogee"},
            }
        )
        recovery.append(
            {
                "type": "parachute",
                "name": "Main",
                "diameter_m": _span(p["chute"], 0.4, 4.0) * max(1.0, diameter / 0.1),
                "material": surface,
                "packed_length_m": 0.08,
                "packed_diameter_m": "auto",
                "position": {"from": "top", "offset_m": 0.12},
                "deploy": {"event": "altitude", "altitude_m": round(_span(p["main_altitude"], low + 5, high - 5), 1)},
            }
        )
    else:
        recovery.append(
            {
                "type": "parachute",
                "name": "Chute",
                "diameter_m": _span(p["chute"], 0.2, 3.0) * max(1.0, diameter / 0.1),
                "material": surface,
                "packed_length_m": 0.05,
                "packed_diameter_m": "auto",
                "position": {"from": "top", "offset_m": 0.05},
                "deploy": {"event": "apogee"},
            }
        )
    main_children += [
        mount,
        rings,
        fins,
        *recovery,
        {
            "type": "shock_cord",
            "name": "Cord",
            "cord_length_m": 1.0,
            "material": "Kevlar 12-strand (3.2 mm, 1/8 in)",
            "packed_length_m": 0.03,
            "packed_diameter_m": "auto",
            "position": {"from": "top", "offset_m": 0.02},
        },
    ]
    body = {
        "type": "body_tube",
        "name": "Airframe",
        "length_m": round(body_length, 4),
        "outer_diameter_m": diameter if not two else round(diameter, 5),
        "wall_thickness_m": wall,
        "material": tube_material,
        "children": main_children,
    }
    nose = {
        "type": "nose_cone",
        "name": "Nose",
        "shape": "ogive",
        "shape_parameter": 1.0,
        "length_m": round(nose_length, 4),
        "base_diameter_m": nose_diameter,
        "wall_thickness_m": 0.002,
        "material": "Polystyrene" if not high_power else "Fiberglass",
        "shoulder_length_m": 0.5 * (nose_diameter if isinstance(nose_diameter, float) else diameter),
        "shoulder_diameter_m": (nose_diameter if isinstance(nose_diameter, float) else diameter) - 2 * wall - 0.0005,
        "shoulder_thickness_m": 0.0015,
    }
    return {
        "rocket": {
            "type": "rocket",
            "name": f"Witness for {brief['brief_id']}",
            "children": [{"type": "stage", "name": "Sustainer", "children": [nose, *tubes, body]}],
        }
    }


def _violation(check: dict[str, Any]) -> float:
    """Measure how far a failed check misses its limit, as a relative amount.

    Args:
        check: A failed check record.

    Returns:
        The relative miss, or 1 when the limit is not a simple bound.
    """
    value, limit = check["value"], check["limit"]
    if isinstance(value, (int, float)) and isinstance(limit, str):
        numbers = _NUMBER.findall(limit)
        if numbers and (limit.startswith((">=", "<="))):
            bound = float(numbers[0])
            return min(5.0, abs(value - bound) / max(abs(bound), 1e-6))
    return 1.0


def loss(brief: Brief, record: dict[str, Any]) -> float:
    """Turn an evaluation record into a search loss: 0 is perfect, above 1 means a failed check.

    Args:
        brief: The brief.
        record: Result of competition.evaluate.

    Returns:
        The loss.
    """
    if record["status"] in ("unparseable", "invalid_design", "build_error"):
        return 20.0 + len(record["issues"])
    failed = [c for c in record["checks"] if not c["passed"] and c["check_id"] != "declared_target"]
    apogees = [f["apogee_m"] or 0.0 for f in record["flights"]]
    objective = brief["objective"]
    if objective["kind"] == "declared":
        mean = sum(apogees) / len(apogees)
        target = min(max(mean, objective["min_m"]), objective["max_m"])
        miss = sum(abs(a - target) for a in apogees) / len(apogees) / (0.3 * target) + abs(mean - target) / target
    else:
        target = objective["target_m"]
        miss = sum(abs(a - target) for a in apogees) / len(apogees) / (0.3 * target)
    if failed:
        return 1.0 + sum(_violation(c) for c in failed) + 0.1 * min(miss, 3.0)
    return min(miss, 1.0)


def _submission(design: dict[str, Any], brief: Brief, record: dict[str, Any] | None) -> str:
    """Serialise a design, adding a declared target for declared objectives.

    Args:
        design: Design submission.
        brief: The brief.
        record: A previous evaluation, used to place the declared target at the mean apogee.

    Returns:
        Submission JSON text.
    """
    objective = brief["objective"]
    if objective["kind"] == "declared":
        mean = (
            objective["min_m"]
            if record is None
            else sum(f["apogee_m"] or 0.0 for f in record["flights"]) / len(record["flights"])
        )
        design = {**design, "declared_target_m": round(min(max(mean, objective["min_m"]), objective["max_m"]), 2)}
    return json.dumps(design)


def _accepted(best: tuple[float, dict[str, Any], dict[str, Any], Motor] | None, level: float = STOP_QUALITY) -> bool:
    """Check whether the best design so far passes every check with Quality at a level.

    Args:
        best: Best (loss, design, record, motor) so far, or None.
        level: Quality required.

    Returns:
        Whether the design reaches the level.
    """
    return best is not None and best[2]["status"] == "completed" and best[2]["quality"] >= level


def probe_motors(run: Callable[[dict[str, Any]], dict[str, Any]], brief: Brief) -> list[Probe]:
    """Fly the lean starting design with up to PROBES of the brief's motors.

    Args:
        run: Flies a design and returns its evaluation record.
        brief: The brief whose motor rules pick the candidates.

    Returns:
        One probe per motor tried: the motor, its mean apogee, whether every legal check passed, and the status.
    """
    found = candidate_motors(brief)
    if len(found) > PROBES:
        found = [found[round(i * (len(found) - 1) / (PROBES - 1))] for i in range(PROBES)]
    probes = []
    for motor in found:
        record = run(make_design(brief, motor, PROBE))
        apogee = sum(f["apogee_m"] or 0.0 for f in record["flights"]) / max(1, len(record["flights"]))
        legal = all(c["passed"] for c in record["checks"] if c["category"] == "legal")
        probes.append(Probe(motor, apogee, legal, record["status"]))
    return probes


def search_brief(
    brief_id: str,
    budget: int,
    app: str,
    briefs_dir: Path = TIER1_BRIEFS_DIR,
    stop_quality: float = STOP_QUALITY,
) -> dict[str, Any]:
    """Search one brief in its own process and JVM.

    Args:
        brief_id: Brief to solve.
        budget: Evaluations allowed per motor.
        app: OpenRocket app bundle path.
        briefs_dir: Directory holding the brief.
        stop_quality: Quality at which the search stops improving; at least ACCEPT_QUALITY.

    Returns:
        The best witness found, with its Quality and the search effort.

    Raises:
        ImportError: The search extra (cma) is not installed.
    """
    if cma is None:
        raise ImportError("Install the search extra: uv sync --extra search")
    brief = get_brief(brief_id, briefs_dir)
    started = time.time()
    evaluations = 0
    with open_worker(Path(app)) as helper:

        def run(design: dict[str, Any]) -> dict[str, Any]:
            """Fly a design, placing any declared target at its mean apogee."""
            nonlocal evaluations
            evaluations += 1
            record = evaluate(helper, brief, _submission(design, brief, None))
            if brief["objective"]["kind"] == "declared" and record["flights"]:
                record = evaluate(helper, brief, _submission(design, brief, record))
            return record

        target = brief["objective"].get("target_m") or (brief["objective"]["min_m"] + brief["objective"]["max_m"]) / 2

        # Prefer legal motors that overshoot a little: ballast and drag can only bring the apogee down.
        def rank(probe: Probe) -> tuple[bool, float]:
            """Order probes: legal first, then by how close the apogee is to 1.1 x target."""
            return (not probe.legal, abs(math.log(max(probe.apogee_m, 1.0) / (1.1 * target))))

        ranked = sorted(probe_motors(run, brief), key=rank)[:MOTORS_TRIED]
        best: tuple[float, dict[str, Any], dict[str, Any], Motor] | None = None
        for motor, *_ in ranked:
            options = {
                "bounds": [0.0, 1.0],
                "maxfevals": budget,
                "popsize": 10,
                "verbose": -9,
                "seed": 1,
                "tolfun": 1e-5,
            }
            strategy = cma.CMAEvolutionStrategy(list(PROBE), 0.25, options)
            while not strategy.stop():
                xs = strategy.ask()
                results = []
                for x in xs:
                    design = make_design(brief, motor, list(x))
                    record = run(design)
                    value = loss(brief, record)
                    results.append(value)
                    if best is None or value < best[0]:
                        best = (value, design, record, motor)
                strategy.tell(xs, results)
                if _accepted(best, stop_quality):
                    break
            if _accepted(best, stop_quality):
                break
    if best is None:
        return {"brief_id": brief_id, "found": False, "evaluations": evaluations, "seconds": time.time() - started}
    _, design, record, motor = best
    return {
        "brief_id": brief_id,
        "found": _accepted(best, ACCEPT_QUALITY),
        "status": record["status"],
        "quality": record["quality"],
        "failed_checks": (record["score"] or {}).get("failed_checks", []),
        "apogees_m": [f["apogee_m"] for f in record["flights"]],
        "motor": f"{motor.manufacturer} {motor.designation}",
        "submission": json.loads(_submission(design, brief, record)),
        "evaluations": evaluations,
        "seconds": round(time.time() - started, 1),
    }


def main() -> None:
    """Search the requested briefs in parallel and save each witness that is found."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("brief_ids", nargs="*", help="Default: every tier 1 brief.")
    parser.add_argument("--budget", type=int, default=200, help="Evaluations per motor.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", type=Path, default=TIER1_WITNESS_DIR)
    parser.add_argument("--openrocket-app", default=os.environ.get("OPENROCKET_APP", DEFAULT_APP))
    parser.add_argument("--briefs-dir", type=Path, default=TIER1_BRIEFS_DIR, help="Default: the tier 1 briefs.")
    parser.add_argument(
        "--stop-quality",
        type=float,
        default=STOP_QUALITY,
        help=f"Stop improving at this Quality (at least {ACCEPT_QUALITY}); a witness needs {ACCEPT_QUALITY}.",
    )
    args = parser.parse_args()
    if args.stop_quality < ACCEPT_QUALITY:
        parser.error(f"--stop-quality must be at least {ACCEPT_QUALITY}.")
    ids = args.brief_ids or [b["brief_id"] for b in list_briefs(args.briefs_dir)]
    args.out.mkdir(parents=True, exist_ok=True)
    # One JVM per process: JPype cannot restart a JVM, so each brief gets a fresh worker process.
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        futures = {
            pool.submit(
                search_brief, brief_id, args.budget, args.openrocket_app, args.briefs_dir, args.stop_quality
            ): brief_id
            for brief_id in ids
        }
        for future in as_completed(futures):
            result = future.result()
            summary = {
                k: result.get(k)
                for k in ("brief_id", "found", "status", "quality", "failed_checks", "motor", "evaluations", "seconds")
            }
            print(json.dumps(summary), flush=True)
            if result.get("found"):
                path = args.out / f"{result['brief_id']}.json"
                path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
