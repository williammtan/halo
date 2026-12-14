"""Load the pinned OpenRocket runtime and simulate an approved classroom design."""

from __future__ import annotations

import math
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from zipfile import ZipFile

from openrocket_env.constants.egg_payload import (
    EGG_LIFTOFF_LIMIT_KG,
    EGG_PAYLOAD_COMPONENT,
    EGG_PAYLOAD_KITS,
    EGG_PAYLOAD_POSITION,
    EGG_PAYLOAD_POSITIONS_M,
)
from openrocket_env.constants.kit import KIT_CATALOGS, KIT_NAME, SLOTS
from openrocket_env.constants.native_presets import NATIVE_PRESET_COMPONENTS, NATIVE_PRESET_KIT, OPENROCKET_PRESETS
from openrocket_env.constants.simulation import (
    ENGINE_VERSION,
    SIMULATION_SEED,
    WIND_SPEED_DEVIATION_MPS,
    WIND_SPEED_MPS,
)

if TYPE_CHECKING:
    from orhelper import Helper

try:
    import orhelper
except ImportError:
    orhelper = None


def runtime_paths(app: Path, java_home: str | None = None) -> tuple[Path, Path]:
    """Find the OpenRocket JAR and the JVM library for a macOS bundle, an install folder, or a bare JAR.

    Linux images install OpenRocket as a JAR (or an install folder with a bundled JRE) and Java
    separately, so JAVA_HOME selects the JVM there. The macOS app bundle carries both.

    Args:
        app: The OpenRocket.app bundle, an install folder, or the OpenRocket-24.12.jar file itself.
        java_home: A Java installation to use; defaults to the JAVA_HOME environment variable.

    Returns:
        The JAR path and the JVM shared library path.

    Raises:
        FileNotFoundError: The JAR or a JVM library cannot be found.
    """
    app = app.resolve()
    jar_name = f"OpenRocket-{ENGINE_VERSION}.jar"
    bundled_jre: Path | None = None
    if app.is_file():
        jar = app
    elif (app / "Contents" / "Resources").is_dir():
        resources = app / "Contents" / "Resources"
        jar = resources / "app" / "jar" / jar_name
        bundled_jre = resources / "jre.bundle" / "Contents" / "Home"
    else:
        jar = next(iter(sorted(app.rglob(jar_name))), app / jar_name)
        bundled_jre = app / "jre"
    if not jar.is_file():
        raise FileNotFoundError(f"OpenRocket {ENGINE_VERSION} JAR not found at {app}")
    homes = [Path(h) for h in (java_home or os.environ.get("JAVA_HOME"),) if h]
    if bundled_jre is not None:
        # The macOS bundle's JRE is known to work, so it wins over a machine-wide JAVA_HOME;
        # an install folder uses JAVA_HOME first and falls back to its own JRE.
        bundle = bundled_jre.name == "Home"
        homes = [bundled_jre, *homes] if bundle else [*homes, bundled_jre]
    for home in homes:
        for library in (
            "lib/server/libjvm.so",
            "lib/server/libjvm.dylib",
            "jre/lib/server/libjvm.so",
            "bin/server/jvm.dll",
        ):
            if (home / library).is_file():
                return jar, home / library
    raise FileNotFoundError(
        f"No JVM library found; set JAVA_HOME to a Java 17 or later installation (looked in {homes})."
    )


@contextmanager
def open_worker(app: Path) -> Generator[Helper, None, None]:
    """Start one headless OpenRocket worker with isolated Java preferences.

    Args:
        app: The OpenRocket 24.12 macOS app bundle, an install folder, or the JAR file (see runtime_paths).

    Yields:
        The OpenRocket file and simulation interface.

    Raises:
        FileNotFoundError: The JAR or JVM library is missing.
        RuntimeError: The app reports a different OpenRocket version.
    """
    if orhelper is None:
        raise ImportError("Install orhelper to start the OpenRocket worker.")
    jar, jvm = runtime_paths(app)

    with (
        TemporaryDirectory(prefix="openrocket-classroom-") as java_home,
        orhelper.OpenRocketInstance(
            jar=jar,
            jvm=jvm,
            jvm_args=[
                "-Djava.awt.headless=true",
                f"-Duser.home={java_home}",
                f"-Djava.util.prefs.userRoot={java_home}",
            ],
            log_level="ERROR",
        ) as instance,
    ):
        version = str(instance.openrocket_core.util.BuildProperties.getVersion())
        if version != ENGINE_VERSION:
            raise RuntimeError(f"Expected OpenRocket {ENGINE_VERSION}, got {version}")
        yield orhelper.Helper(instance)


def simulate_design(
    helper: Helper, parts: dict[str, str], artifact: Path | None, *, kit: str = KIT_NAME
) -> dict[str, object]:
    """Build a fresh design and run the fixed classroom simulation.

    Args:
        helper: Interface from an active OpenRocket worker.
        parts: Part choices already validated for the task.
        artifact: Destination path for the OpenRocket design, or None to measure the flight only.
        kit: Name of the supported kit in the task.

    Returns:
        The run status, artifact name, peak altitude, and simulator warnings.

    Raises:
        RuntimeError: The worker is inactive or the fixture has an unexpected simulation count.
    """
    core = helper.openrocket_core
    if core is None:
        raise RuntimeError("Start the OpenRocket worker before simulating a design.")
    catalog = KIT_CATALOGS[kit]
    fixture = catalog["fixture"]
    if kit == NATIVE_PRESET_KIT:
        member = "/".join(parts[slot] for slot in NATIVE_PRESET_COMPONENTS) + ".ork"
        with ZipFile(fixture) as variants, TemporaryDirectory() as directory:
            design = Path(directory) / "fixture.ork"
            design.write_bytes(variants.read(member))
            document = helper.load_doc(design)
            # OpenRocket reads decals from the source file when it saves the design.
            return _simulate_document(core, helper, document, artifact)

    document = helper.load_doc(fixture)
    rocket = document.getRocket()
    if kit in EGG_PAYLOAD_KITS:
        dao = core.startup.Application.getComponentPresetDao()
        for slot, name in NATIVE_PRESET_COMPONENTS.items():
            entry = OPENROCKET_PRESETS[parts[slot]]
            component = helper.get_component_named(rocket, name)
            preset = next(
                (
                    option
                    for option in dao.find(entry["manufacturer"], entry["part_number"])
                    if str(option.getDigest()) == entry["digest"] and option.getType() == component.getPresetType()
                ),
                None,
            )
            if preset is None:
                raise RuntimeError(f"The OpenRocket runtime lacks the exact preset for {slot}.")
            component.loadPreset(preset)
        payload = helper.get_component_named(rocket, EGG_PAYLOAD_COMPONENT)
        position = (
            catalog["fixed_payload_position"] if "fixed_payload_position" in catalog else parts[EGG_PAYLOAD_POSITION]
        )
        payload.setAxialOffset(EGG_PAYLOAD_POSITIONS_M[position])
        return _simulate_document(core, helper, document, artifact, liftoff_mass_limit_kg=EGG_LIFTOFF_LIMIT_KG)

    for slot, part in parts.items():
        entry = SLOTS[slot]
        _, material = entry["options"][part]
        if material is not None:
            component = helper.get_component_named(rocket, entry["component"])
            material_type = component.getMaterial().getType()
            name, density = material
            replacement = core.material.Material.newMaterial(material_type, name, density, False)
            component.setMaterial(replacement)
    return _simulate_document(core, helper, document, artifact)


def _simulate_document(
    core: Any, helper: Helper, document: Any, artifact: Path | None, *, liftoff_mass_limit_kg: float | None = None
) -> dict[str, object]:
    """Run and save the single fixed simulation in a loaded design.

    Args:
        core: Active OpenRocket Java package.
        helper: Interface to the active worker.
        document: Loaded OpenRocket design with its source file still available.
        artifact: Destination path for the saved OpenRocket design, or None to skip saving.
        liftoff_mass_limit_kg: Motor's rated liftoff limit for the egg fixture.

    Returns:
        The run status, artifact name, peak altitude, and simulator warnings.

    Raises:
        RuntimeError: The design has an unexpected simulation count.
    """
    if document.getSimulationCount() != 1:
        raise RuntimeError("The classroom fixture must contain one simulation.")

    simulation = document.getSimulation(0)
    options = simulation.getOptions()
    options.setWindSpeedAverage(WIND_SPEED_MPS)
    options.setWindSpeedDeviation(WIND_SPEED_DEVIATION_MPS)
    options.setRandomSeed(SIMULATION_SEED)

    failure = None
    try:
        # The orhelper convenience method chooses a new seed for each run.
        simulation.simulate()
    except core.simulation.exception.SimulationException as error:
        failure = str(error)

    data = simulation.getSimulatedData()
    warnings = []
    peak = None
    liftoff_mass = None
    if data is not None:
        warnings = [str(warning) for warning in data.getWarningSet()]
        event_types = {event.getType() for branch in data.getBranches() for event in branch.getEvents()}
        if core.simulation.FlightEvent.Type.SIM_ABORT in event_types:
            failure = failure or "OpenRocket reported a simulation abort."
        if liftoff_mass_limit_kg is not None and failure is None:
            if core.simulation.FlightEvent.Type.LAUNCHROD not in event_types:
                failure = "The design did not leave the launch rod."
            else:
                mass = float(data.getBranch(0).get(core.simulation.FlightDataType.TYPE_MASS)[0])
                liftoff_mass = mass if math.isfinite(mass) else None
                if liftoff_mass is None or not 0 < liftoff_mass <= liftoff_mass_limit_kg:
                    failure = "The design exceeds the fixed motor's rated liftoff mass or has an invalid mass."
        altitude = float(data.getMaxAltitude())
        if math.isfinite(altitude):
            peak = altitude
    if failure is None and peak is None:
        failure = "OpenRocket returned no finite peak altitude."

    if artifact is not None:
        staged = artifact.with_name(".pending-design.ork")
        helper.save_doc(staged, document)
        staged.replace(artifact)
    result: dict[str, object] = {
        "status": "simulation_failed" if failure else "completed",
        "design": None if artifact is None else artifact.name,
        "peak_altitude_m": None if failure else peak,
        "warnings": warnings,
        "error": failure,
    }
    if liftoff_mass_limit_kg is not None:
        result["liftoff_mass_kg"] = liftoff_mass
    return result
