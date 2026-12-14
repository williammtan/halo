"""Share one OpenRocket worker across the integration tests, since JPype starts one JVM per process."""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from openrocket_env.constants.simulation import DEFAULT_APP
from openrocket_env.simulator import open_worker


@pytest.fixture(scope="session")
def openrocket() -> Iterator[Any]:
    """Start the pinned OpenRocket worker once for the session.

    Yields:
        The OpenRocket helper.
    """
    with open_worker(Path(os.environ.get("OPENROCKET_APP", DEFAULT_APP)).resolve()) as helper:
        yield helper
