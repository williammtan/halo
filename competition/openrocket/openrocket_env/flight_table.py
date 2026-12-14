"""Read the OpenRocket results for the complete classroom kit catalog."""

import json
import math
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from openrocket_env.constants.kit import KIT_CATALOGS, KIT_NAME
from openrocket_env.constants.simulation import ENGINE_VERSION, SCENARIO


def flight_metadata(kit: str = KIT_NAME) -> dict[str, str]:
    """Read the provenance of the classroom flights.

    Args:
        kit: Name of the supported kit.

    Returns:
        The engine version, scenario, fixture fingerprints, and any fixed payload position.

    Raises:
        OSError: The OpenRocket fixture cannot be read.
    """
    catalog = KIT_CATALOGS[kit]
    metadata = {
        "engine_version": ENGINE_VERSION,
        "scenario": SCENARIO,
        "fixture_sha256": sha256(catalog["fixture"].read_bytes()).hexdigest(),
    }
    if "preset_catalog" in catalog:
        metadata["preset_catalog_sha256"] = sha256(catalog["preset_catalog"].read_bytes()).hexdigest()
    if "fixed_payload_position" in catalog:
        metadata["fixed_payload_position"] = catalog["fixed_payload_position"]
    return metadata


def load_flight_table(path: Path | None = None, *, kit: str = KIT_NAME) -> dict[tuple[tuple[str, str], ...], float]:
    """Read exactly one usable altitude for each approved configuration.

    Args:
        path: Override the path to the trusted flight table.
        kit: Name of the supported kit.

    Returns:
        Peak altitude by sorted pairs of slot and part IDs.

    Raises:
        OSError: The flight table or OpenRocket fixture cannot be read.
        ValueError: The results do not match the current fixture or catalog.
    """
    catalog = KIT_CATALOGS[kit]
    path = catalog["flight_table"] if path is None else path
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            table = json.loads(archive.read("flights.json"))
    else:
        table = json.loads(path.read_text(encoding="utf-8"))
    metadata = flight_metadata(kit)
    if not isinstance(table, dict) or any(table.get(key) != value for key, value in metadata.items()):
        raise ValueError("The flight table does not match the OpenRocket fixture and scenario.")
    flights = table.get("flights")
    configurations = catalog["configurations"]
    if not isinstance(flights, list) or len(flights) != len(configurations):
        raise ValueError("The flight table needs one flight per approved configuration.")

    altitudes = {}
    for flight, parts in zip(flights, configurations, strict=True):
        if not isinstance(flight, dict) or flight.get("parts") != parts:
            raise ValueError("The flight table must list each approved configuration in catalog order.")
        altitude = flight.get("peak_altitude_m")
        if type(altitude) not in (float, int) or not 0 < altitude < math.inf:
            raise ValueError("The flight table needs a finite positive altitude in meters for each flight.")
        altitudes[tuple(sorted(parts.items()))] = float(altitude)
    return altitudes
