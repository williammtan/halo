"""Read the measurements the brief checks need from one finished OpenRocket simulation."""

from __future__ import annotations

import bisect
import math
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from typing import Any

from openrocket_env.constants.briefs import STANDARD_GRAVITY

SERIES = {
    "time_s": "TYPE_TIME",
    "altitude_m": "TYPE_ALTITUDE",
    "vertical_speed_mps": "TYPE_VELOCITY_Z",
    "speed_mps": "TYPE_VELOCITY_TOTAL",
    "acceleration_mps2": "TYPE_ACCELERATION_TOTAL",
    "mach": "TYPE_MACH_NUMBER",
    "stability_cal": "TYPE_STABILITY",
    "cp_m": "TYPE_CP_LOCATION",
    "cg_m": "TYPE_CG_LOCATION",
    "thrust_n": "TYPE_THRUST_FORCE",
    "drag_n": "TYPE_DRAG_FORCE",
    "mass_kg": "TYPE_MASS",
    "x_m": "TYPE_POSITION_X",
    "y_m": "TYPE_POSITION_Y",
    "angle_of_attack_deg": "TYPE_AOA",
}


@dataclass
class Event:
    """One flight event on a branch."""

    kind: str
    time_s: float
    altitude_m: float | None
    source: str | None
    detail: str | None = None


@dataclass
class BranchMetrics:
    """Measurements of one separately flying part of the rocket."""

    name: str
    landed: bool
    apogee_m: float | None
    landing_speed_mps: float | None
    landing_energy_j: float | None
    descent_time_s: float | None
    drift_m: float | None
    deployments: list[Event] = field(default_factory=list)
    drogue_descent_mps: float | None = None
    main_deploy_altitude_m: float | None = None


@dataclass
class FlightMetrics:
    """Measurements of one flight in one brief condition."""

    condition_id: str
    status: str
    error: str | None = None
    apogee_m: float | None = None
    apogee_time_s: float | None = None
    liftoff_mass_kg: float | None = None
    rail_exit_speed_mps: float | None = None
    thrust_to_weight: float | None = None
    max_mach: float | None = None
    max_speed_mps: float | None = None
    stability_min_cal: float | None = None
    stability_max_cal: float | None = None
    stability_rail_exit_cal: float | None = None
    stability_min_pct: float | None = None
    stability_max_pct: float | None = None
    stability_rail_exit_pct: float | None = None
    branches: list[BranchMetrics] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    series: dict[str, list[float | None]] = field(default_factory=dict)

    def record(self, *, include_series: bool = False) -> dict[str, Any]:
        """Convert the metrics to plain JSON data.

        Args:
            include_series: Keep the full time series.

        Returns:
            The metrics as a dictionary.
        """
        data = asdict(self)
        if not include_series:
            data.pop("series")
        return data


def _finite(value: Any) -> float | None:
    """Convert a Java number to a finite float, or None.

    Args:
        value: Java or Python number, or None.

    Returns:
        The float, or None when missing or not finite.
    """
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _at(times: list[float], values: list[float | None], when: float) -> float | None:
    """Interpolate a series at a time, skipping missing samples.

    Args:
        times: Sample times, increasing.
        values: Samples, possibly with None.
        when: Time to read.

    Returns:
        The interpolated value, or None.
    """
    index = bisect.bisect_left(times, when)
    for low, high in ((index - 1, index), (index, index + 1)):
        if 0 <= low < len(times) and 0 <= high < len(times):
            a, b = values[low], values[high]
            if a is not None and b is not None and times[high] > times[low]:
                fraction = (when - times[low]) / (times[high] - times[low])
                return a + max(0.0, min(1.0, fraction)) * (b - a)
    nearest = min(range(len(times)), key=lambda i: abs(times[i] - when), default=None)
    return values[nearest] if nearest is not None else None


def _series(core: Any, branch: Any) -> dict[str, list[float | None]]:
    """Read every tracked series of one branch.

    Args:
        core: Active OpenRocket Java package.
        branch: OpenRocket flight data branch.

    Returns:
        Series keyed by name, aligned with time.
    """
    types = core.simulation.FlightDataType
    out: dict[str, list[float | None]] = {}
    for name, constant in SERIES.items():
        raw = branch.get(getattr(types, constant))
        out[name] = [] if raw is None else [_finite(v) for v in raw]
    if out["angle_of_attack_deg"]:
        out["angle_of_attack_deg"] = [None if v is None else math.degrees(v) for v in out["angle_of_attack_deg"]]
    return out


def _events(branch: Any, times: list[float], altitude: list[float | None]) -> list[Event]:
    """List a branch's flight events with the altitude at each.

    Args:
        branch: OpenRocket flight data branch.
        times: Branch sample times.
        altitude: Branch altitude series.

    Returns:
        Events in time order.
    """
    events = []
    for event in branch.getEvents():
        when = float(event.getTime())
        source = event.getSource()
        kind = str(event.getType().name())
        data = event.getData()
        # An abort carries OpenRocket's reason, such as tumbling under thrust or no liftoff.
        detail = str(data.getMessageDescription()) if kind == "SIM_ABORT" and data is not None else None
        events.append(
            Event(
                kind=kind,
                time_s=when,
                altitude_m=_at(times, altitude, when) if times else None,
                source=None if source is None else str(source.getName()),
                detail=detail,
            )
        )
    return sorted(events, key=lambda e: e.time_s)


def _window(times: list[float], values: list[float | None], start: float, end: float) -> list[float]:
    """Collect finite samples inside a time window.

    Args:
        times: Sample times.
        values: Samples.
        start: Window start, inclusive.
        end: Window end, inclusive.

    Returns:
        The samples in the window.
    """
    return [v for t, v in zip(times, values, strict=True) if start <= t <= end and v is not None]


def _time_average(times: list[float], values: list[float | None], start: float, end: float) -> float | None:
    """Average a series over a time window, weighting samples by time.

    Args:
        times: Sample times.
        values: Samples.
        start: Window start.
        end: Window end.

    Returns:
        The time-weighted mean, or None if the window has fewer than two samples.
    """
    points = [(t, v) for t, v in zip(times, values, strict=True) if start <= t <= end and v is not None]
    if len(points) < 2 or points[-1][0] <= points[0][0]:
        return None
    area = sum((t1 - t0) * (v0 + v1) / 2 for (t0, v0), (t1, v1) in pairwise(points))
    return area / (points[-1][0] - points[0][0])


def _branch_metrics(name: str, s: dict[str, list[float | None]], events: list[Event]) -> BranchMetrics:
    """Measure one branch's descent and landing.

    Args:
        name: Branch name.
        s: Branch series.
        events: Branch events.

    Returns:
        The branch measurements.
    """
    times = [t for t in s["time_s"] if t is not None]
    landed = any(e.kind == "GROUND_HIT" for e in events)
    altitude = s["altitude_m"]
    finite_altitudes = [a for a in altitude if a is not None]
    apogee = max(finite_altitudes) if finite_altitudes else None
    apogee_time = times[altitude.index(apogee)] if apogee is not None else None
    deployments = [e for e in events if e.kind == "RECOVERY_DEVICE_DEPLOYMENT"]
    metrics = BranchMetrics(name, landed, apogee, None, None, None, None, deployments)
    if landed and times:
        vz = next((v for v in reversed(s["vertical_speed_mps"]) if v is not None), None)
        mass = next((m for m in reversed(s["mass_kg"]) if m is not None), None)
        if vz is not None:
            metrics.landing_speed_mps = abs(vz)
            if mass is not None:
                metrics.landing_energy_j = 0.5 * mass * vz * vz
        ground = next(e.time_s for e in events if e.kind == "GROUND_HIT")
        if apogee_time is not None:
            metrics.descent_time_s = ground - apogee_time
        x = next((v for v in reversed(s["x_m"]) if v is not None), None)
        y = next((v for v in reversed(s["y_m"]) if v is not None), None)
        if x is not None and y is not None:
            metrics.drift_m = math.hypot(x, y)
    if len(deployments) >= 2:
        first, second = deployments[0].time_s, deployments[1].time_s
        # Skip the opening transient: use the second half of the drogue-only descent.
        speeds = [abs(v) for v in _window(times, s["vertical_speed_mps"], first + (second - first) / 2, second)]
        metrics.drogue_descent_mps = sum(speeds) / len(speeds) if speeds else None
        metrics.main_deploy_altitude_m = deployments[1].altitude_m
    elif deployments:
        metrics.main_deploy_altitude_m = deployments[0].altitude_m
    return metrics


def measure_flight(core: Any, simulation: Any, condition_id: str, length_m: float | None) -> FlightMetrics:
    """Measure a finished simulation for the brief checks.

    Args:
        core: Active OpenRocket Java package.
        simulation: OpenRocket simulation after simulate().
        condition_id: The brief condition flown.
        length_m: Rocket length at liftoff, for stability as a share of length.

    Returns:
        The flight measurements.
    """
    data = simulation.getSimulatedData()
    if data is None or data.getBranchCount() == 0:
        return FlightMetrics(condition_id, "error", "OpenRocket produced no flight data.")
    metrics = FlightMetrics(condition_id, "completed")
    metrics.warnings = sorted({str(w) for w in data.getWarningSet()})
    for index in range(data.getBranchCount()):
        branch = data.getBranch(index)
        s = _series(core, branch)
        times = [t for t in s["time_s"] if t is not None]
        events = _events(branch, times, s["altitude_m"])
        metrics.branches.append(_branch_metrics(str(branch.getName()), s, events))
        if index == 0:
            metrics.series, metrics.events = s, events
    s, events = metrics.series, metrics.events
    times = [t for t in s["time_s"] if t is not None]
    aborts = [
        e for b in range(data.getBranchCount()) for e in _events(data.getBranch(b), [], []) if e.kind == "SIM_ABORT"
    ]
    if aborts:
        reasons = sorted({e.detail for e in aborts if e.detail})
        metrics.status = "aborted"
        metrics.error = "OpenRocket aborted the simulation" + (f": {'; '.join(reasons)}" if reasons else ".")
    elif not all(b.landed for b in metrics.branches):
        metrics.status, metrics.error = "timeout", "A part of the rocket did not land before the time limit."
    main = metrics.branches[0]
    metrics.apogee_m = main.apogee_m
    metrics.apogee_time_s = next((e.time_s for e in events if e.kind == "APOGEE"), None)
    masses = [m for m in s["mass_kg"] if m is not None]
    metrics.liftoff_mass_kg = masses[0] if masses else None
    rail = next((e.time_s for e in events if e.kind == "LAUNCHROD"), None)
    burnouts = [
        e.time_s
        for e in events
        if e.kind == "BURNOUT" and (metrics.apogee_time_s is None or e.time_s <= metrics.apogee_time_s)
    ]
    if rail is not None:
        metrics.rail_exit_speed_mps = _at(times, s["speed_mps"], rail)
        end = max(burnouts) if burnouts else (metrics.apogee_time_s or rail)
        stability = _window(times, s["stability_cal"], rail, end)
        if stability:
            metrics.stability_min_cal, metrics.stability_max_cal = min(stability), max(stability)
        metrics.stability_rail_exit_cal = _at(times, s["stability_cal"], rail)
        if length_m:
            margin = [
                None if cp is None or cg is None else 100.0 * (cp - cg) / length_m
                for cp, cg in zip(s["cp_m"], s["cg_m"], strict=True)
            ]
            percent = _window(times, margin, rail, end)
            if percent:
                metrics.stability_min_pct, metrics.stability_max_pct = min(percent), max(percent)
            metrics.stability_rail_exit_pct = _at(times, margin, rail)
    first_burnout = min((e.time_s for e in events if e.kind == "BURNOUT"), default=None)
    average_thrust = _time_average(times, s["thrust_n"], 0.0, first_burnout) if first_burnout else None
    if average_thrust is not None and metrics.liftoff_mass_kg:
        # Average thrust of the motors lit at launch, over their burn, against liftoff weight.
        metrics.thrust_to_weight = average_thrust / (metrics.liftoff_mass_kg * STANDARD_GRAVITY)
    machs = [m for b in range(data.getBranchCount()) for m in _series(core, data.getBranch(b))["mach"] if m is not None]
    metrics.max_mach = max(machs) if machs else None
    speeds = [v for v in s["speed_mps"] if v is not None]
    metrics.max_speed_mps = max(speeds) if speeds else None
    return metrics
