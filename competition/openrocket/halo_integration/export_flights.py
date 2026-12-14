"""Export the measured classroom flight table with the pinned OpenRocket app."""

import json
import os
from argparse import ArgumentParser
from pathlib import Path

from openrocket_env.constants.kit import KIT_CATALOGS, KIT_NAME
from openrocket_env.constants.simulation import DEFAULT_APP
from openrocket_env.flight_table import flight_metadata
from openrocket_env.simulator import open_worker, simulate_design


def main() -> None:
    """Run all approved designs and print a flight table if every run completes.

    Raises:
        OSError: The app bundle, fixture, or temporary files cannot be opened.
        RuntimeError: The worker cannot run the pinned version or a flight fails.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--openrocket-app", type=Path, default=Path(os.environ.get("OPENROCKET_APP", DEFAULT_APP)))
    parser.add_argument("--kit", choices=KIT_CATALOGS, default=KIT_NAME)
    args = parser.parse_args()
    kit = args.kit
    flights = []
    with open_worker(args.openrocket_app) as helper:
        for index, parts in enumerate(KIT_CATALOGS[kit]["configurations"]):
            result = simulate_design(helper, parts, None, kit=kit)
            if result["status"] != "completed":
                raise RuntimeError(f"Flight {index} failed: {result['error']}")
            flights.append({"parts": parts, "peak_altitude_m": result["peak_altitude_m"]})
    print(json.dumps({**flight_metadata(kit), "flights": flights}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
