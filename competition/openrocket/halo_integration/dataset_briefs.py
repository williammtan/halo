"""Write the competition briefs as a Halo dataset: the rendered prompt and the brief for grading."""

import json
from argparse import ArgumentParser
from pathlib import Path

from datasets import Dataset, DatasetDict  # ty: ignore[import-not-found]

from openrocket_env.briefs.load import list_briefs
from openrocket_env.briefs.render import render_prompt
from openrocket_env.constants.halo import COMPETITION_DATASET_DIR, COMPETITION_OVERFIT_DATASET_DIR


def brief_rows() -> list[dict[str, str]]:
    """Render every tier 1 brief as a Halo row.

    Returns:
        Rows with the brief ID, the prompt, and the brief JSON as the private answer.
    """
    return [{"id": b["brief_id"], "prompt": render_prompt(b), "answer": json.dumps(b)} for b in list_briefs()]


def overfit_rows(brief_id: str) -> list[dict[str, str]]:
    """Pick one tier 1 brief as a whole train split, for an overfit check of the training loop.

    Args:
        brief_id: The brief to train on.

    Returns:
        The brief's single row.

    Raises:
        ValueError: No tier 1 brief has that ID.
    """
    rows = [row for row in brief_rows() if row["id"] == brief_id]
    if not rows:
        raise ValueError(f"No tier 1 brief is called {brief_id!r}.")
    return rows


def main() -> None:
    """Write the tier 1 briefs as the test split of a new dataset directory.

    Tier 1 briefs are the benchmark, so they never appear in a training split. Training data comes
    from generated briefs (tier 3), which are not built yet. The one exception is --overfit-brief, which
    also writes that single brief as the train split to check that the training loop can learn it; a
    checkpoint from such a run must not be reported on that brief.

    Raises:
        FileExistsError: The output directory already exists.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help=f"Default: {COMPETITION_DATASET_DIR}, or {COMPETITION_OVERFIT_DATASET_DIR}."
    )
    parser.add_argument("--overfit-brief", help="Also write this brief alone as the train split (overfit check).")
    args = parser.parse_args()
    splits = {"test": Dataset.from_list(brief_rows())}
    if args.overfit_brief:
        splits["train"] = Dataset.from_list(overfit_rows(args.overfit_brief))
    output = args.out or (COMPETITION_OVERFIT_DATASET_DIR if args.overfit_brief else COMPETITION_DATASET_DIR)
    output.mkdir(parents=True, exist_ok=False)
    DatasetDict(splits).save_to_disk(str(output))


if __name__ == "__main__":
    main()
