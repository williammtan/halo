"""Fly a validated design in every condition of a brief with OpenRocket 24.12."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openrocket_env.briefs.schema import Brief
from openrocket_env.constants.briefs import DEFAULT_MAX_TIME_S, DEFAULT_TIME_STEP_S, DEFAULT_TURBULENCE_INTENSITY
from openrocket_env.constants.simulation import SIMULATION_SEED
from openrocket_env.design.build import BuildError, BuiltDesign, build_design
from openrocket_env.design.inspect import DesignFacts, inspect_design
from openrocket_env.flight.measure import FlightMetrics, measure_flight


@dataclass
class FlightResult:
    """Hold a design's build outcome, static facts, and one flight per condition."""

    build_issues: list[str] = field(default_factory=list)
    facts: DesignFacts | None = None
    flights: list[FlightMetrics] = field(default_factory=list)
    design_file: Path | None = None


def configure(core: Any, options: Any, launch: dict[str, Any], condition: dict[str, Any]) -> None:
    """Apply a brief's launch settings and one wind condition to simulation options.

    OpenRocket switches back to the single-level wind model whenever a single-level wind value is
    set or even read, so the model type is set last and wind values are never read back here.

    Args:
        core: Active OpenRocket Java package.
        options: The simulation's options.
        launch: The brief's launch section.
        condition: One entry of launch.conditions.
    """
    options.setLaunchRodLength(float(launch["rod_length_m"]))
    options.setLaunchRodAngle(math.radians(float(launch["rod_angle_deg"])))
    options.setLaunchIntoWind(bool(launch["into_wind"]))
    options.setLaunchAltitude(float(launch["site_altitude_m"]))
    options.setLaunchLatitude(float(launch["latitude_deg"]))
    if "longitude_deg" in launch:
        options.setLaunchLongitude(float(launch["longitude_deg"]))
    options.setTimeStep(float(launch.get("time_step_s", DEFAULT_TIME_STEP_S)))
    options.setMaxSimulationTime(float(launch.get("max_time_s", DEFAULT_MAX_TIME_S)))
    options.setRandomSeed(SIMULATION_SEED)
    if "rod_direction_deg" in launch:
        options.setLaunchRodDirection(math.radians(float(launch["rod_direction_deg"])))
    if "geodetic_method" in launch:
        strategies = core.util.GeodeticComputationStrategy
        options.setGeodeticComputation(getattr(strategies, launch["geodetic_method"].upper()))
    if "max_step_angle_deg" in launch:
        options.setMaximumStepAngle(math.radians(float(launch["max_step_angle_deg"])))
    if "temperature_k" in launch:
        options.setISAAtmosphere(False)
        options.setLaunchTemperature(float(launch["temperature_k"]))
        options.setLaunchPressure(float(launch["pressure_pa"]))
    else:
        options.setISAAtmosphere(True)
    wind_types = core.models.wind.WindModelType
    if "wind_levels" in condition:
        _configure_levels(core, options, condition)
        options.setWindModelType(wind_types.MULTI_LEVEL)
        return
    options.setWindSpeedAverage(float(condition["wind_speed_mps"]))
    options.setWindTurbulenceIntensity(float(condition.get("turbulence_intensity", DEFAULT_TURBULENCE_INTENSITY)))
    options.setWindDirection(math.radians(float(condition.get("wind_direction_deg", 90.0))))
    options.setWindModelType(wind_types.AVERAGE)
    pin_wind_seed(options.getAverageWindModel(), SIMULATION_SEED)


def _configure_levels(core: Any, options: Any, condition: dict[str, Any]) -> None:
    """Replace the multi-level wind profile with the condition's levels, each with a fixed seed.

    Args:
        core: Active OpenRocket Java package.
        options: The simulation's options.
        condition: A condition with wind_levels.
    """
    model = options.getMultiLevelWindModel()
    # The model starts with a default level, and it refuses two levels at one altitude.
    model.clearLevels()
    for level in condition["wind_levels"]:
        model.addWindLevel(
            float(level["altitude_m"]), float(level["speed_mps"]), math.radians(float(level["direction_deg"]))
        )
    turbulence = {
        float(lv["altitude_m"]): lv.get("turbulence_intensity", DEFAULT_TURBULENCE_INTENSITY)
        for lv in condition["wind_levels"]
    }
    for index, level in enumerate(model.getLevels()):
        level.setTurbulenceIntensity(float(turbulence[float(level.getAltitude())]))
        # Each level owns a PinkNoiseWindModel created with a random seed, like the average model.
        model_field = level.getClass().getDeclaredField("model")
        model_field.setAccessible(True)
        pin_wind_seed(model_field.get(level), SIMULATION_SEED + index)
    references = core.models.wind.WindModel.AltitudeReference
    model.setAltitudeReference(getattr(references, condition.get("wind_altitude_reference", "agl").upper()))


def pin_wind_seed(wind_model: Any, seed: int) -> None:
    """Fix the turbulence seed of OpenRocket's average wind model.

    OpenRocket 24.12 seeds PinkNoiseWindModel with a random number when the simulation options are
    created, and SimulationOptions.setRandomSeed does not reach it, so gusts differ on every flight.
    The seed is a private final field copied by clone(), so it is set here by reflection.

    Args:
        wind_model: The options' PinkNoiseWindModel.
        seed: Seed to use for every flight.
    """
    seed_field = wind_model.getClass().getDeclaredField("seed")
    seed_field.setAccessible(True)
    seed_field.setInt(wind_model, seed)


def fly(core: Any, built: BuiltDesign, facts: DesignFacts, brief: Brief) -> list[FlightMetrics]:
    """Fly a built design once per brief condition and measure each flight.

    Args:
        core: Active OpenRocket Java package.
        built: The built design.
        facts: Its static facts, for the rocket length.
        brief: The brief whose conditions to fly.

    Returns:
        One measurement record per condition, in brief order.
    """
    flights = []
    built.rocket.setPerfectFinish(bool(brief["launch"].get("perfect_finish", False)))
    for condition in brief["launch"]["conditions"]:
        simulation = core.document.Simulation(built.document, built.rocket)
        simulation.setName(condition["id"])
        configure(core, simulation.getOptions(), brief["launch"], condition)
        built.document.addSimulation(simulation)
        try:
            simulation.simulate()
        except core.simulation.exception.SimulationException as error:
            flights.append(FlightMetrics(condition["id"], "aborted", f"OpenRocket stopped the simulation: {error}"))
            continue
        flights.append(measure_flight(core, simulation, condition["id"], facts.length_m))
    return flights


def fly_design(
    helper: Any, design: dict[str, Any], brief: Brief, payload_paths: list[str], design_file: Path | None = None
) -> FlightResult:
    """Build a validated design, measure it, fly every brief condition, and optionally save it.

    Args:
        helper: Interface from an active OpenRocket worker.
        design: Submission that passed validation.
        brief: The brief to fly.
        payload_paths: JSON paths of payload mass components, from the validator.
        design_file: Where to save the .ork with one simulation per condition.

    Returns:
        The build issues, or the facts and flights.
    """
    core = helper.openrocket_core
    try:
        built = build_design(core, design)
    except BuildError as error:
        return FlightResult(build_issues=error.issues)
    facts = inspect_design(built, payload_paths)
    flights = fly(core, built, facts, brief)
    result = FlightResult(facts=facts, flights=flights)
    if design_file is not None:
        staged = design_file.with_name(f".pending-{design_file.name}")
        helper.save_doc(staged, built.document)
        staged.replace(design_file)
        result.design_file = design_file
    return result
