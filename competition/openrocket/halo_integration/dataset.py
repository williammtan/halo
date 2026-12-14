"""Build Halo's pilot training split and the classroom finals benchmark."""

import json
from argparse import ArgumentParser
from collections.abc import Iterator
from pathlib import Path

from datasets import Dataset, DatasetDict  # ty: ignore[import-not-found]

from halo_integration.egg_tasks import egg_task_specifications
from openrocket_env.constants.halo import FINALS_TASKS, HALO_DATASET_DIR
from openrocket_env.constants.kit import SLOTS
from openrocket_env.prompts import format_prompt
from openrocket_env.tasks import parse_task


def _task_row(specification: str) -> dict[str, str]:
    """Convert a validated classroom task specification to a Halo row.

    Args:
        specification: JSON with the task ID, brief, target, and allowed parts.

    Returns:
        The row ID, model prompt, and private task specification.

    Raises:
        ValueError: The task specification fails classroom validation.
    """
    task = parse_task(specification)
    return {"id": task["task_id"], "prompt": format_prompt(task), "answer": specification}


def task_rows(targets_cm: range) -> Iterator[dict[str, str]]:
    """Yield deterministic task rows at each target and approved inventory size.

    Args:
        targets_cm: Requested target altitudes, measured in centimeters.

    Yields:
        One Halo row per target and set of allowed parts.

    Raises:
        ValueError: A target fails the classroom task requirements.
    """
    all_parts = {slot: list(entry["options"]) for slot, entry in SLOTS.items()}
    inventories = {
        "full-kit": all_parts,
        "nylon-only": {**all_parts, "recovery_canopy": ["nylon-canopy"]},
        "round-only": {**all_parts, "shock_cord": ["round-cord"]},
    }
    for target_cm in targets_cm:
        target = target_cm / 100
        for inventory, parts in inventories.items():
            task_id = f"classroom-{target_cm}-{inventory}"
            specification = json.dumps(
                {
                    "task_id": task_id,
                    "brief": "Choose a recovery canopy and shock cord for the classroom starter kit. "
                    f"Aim for a simulated peak altitude of {target:.2f} meters.",
                    "target_peak_altitude_m": target,
                    "allowed_parts": parts,
                }
            )
            yield _task_row(specification)


def finals_rows() -> Iterator[dict[str, str]]:
    """Read the checked-in finals tasks in benchmark order.

    Yields:
        One validated Halo row for each finals task.

    Raises:
        OSError: The benchmark file cannot be read.
        ValueError: The benchmark is empty or contains an invalid task.
    """
    specifications = FINALS_TASKS.read_text(encoding="utf-8").splitlines()
    if not specifications:
        raise ValueError("The finals benchmark must include at least one task.")
    for specification in specifications:
        yield _task_row(specification)


def preset_rows() -> Iterator[dict[str, str]]:
    """Yield training tasks for the two-egg OpenRocket preset inventories.

    Yields:
        One Halo row for each training target and its available parts.
    """
    for specification in egg_task_specifications(finals=False):
        yield _task_row(specification)


def main() -> None:
    """Write the pilot train and finals test splits to a new dataset directory.

    Raises:
        FileExistsError: The requested output directory already exists.
        ValueError: A task in either split fails classroom validation.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HALO_DATASET_DIR)
    output = parser.parse_args().out
    dataset = DatasetDict(
        {
            "train": Dataset.from_list(list(preset_rows())),
            "test": Dataset.from_list(list(finals_rows())),
        }
    )
    output.mkdir(parents=True, exist_ok=False)
    dataset.save_to_disk(str(output))


if __name__ == "__main__":
    main()
