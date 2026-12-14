"""Build the GRPO prompt dataset Halo reads from a folder of generated briefs.

    python training/briefs/build_grpo_dataset.py --briefs data/gen-v2-seed3/briefs \
        --ids data/gen-v2-seed3/grpo-1028-selection.json --out runs/grpo-briefs-s3-1028

The train split holds one row per chosen brief (`id`, `prompt`, `answer`); the test split is the 25 tier 1 briefs.
"""

import argparse
import json
from pathlib import Path

from datasets import Dataset, DatasetDict

from openrocket_env.briefs.load import list_briefs, load_brief
from openrocket_env.briefs.render import render_prompt
from openrocket_env.constants.briefs import TIER1_BRIEFS_DIR


def _row(brief: dict) -> dict:
    """Build one dataset row.

    Args:
        brief: A validated brief.

    Returns:
        The row Halo's environmental GRPO reads: the brief ID, the rendered prompt and the brief as JSON.
    """
    return {"id": brief["brief_id"], "prompt": render_prompt(brief), "answer": json.dumps(brief)}


def main() -> None:
    """Write the dataset with `save_to_disk`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--briefs", type=Path, required=True, help="Folder of generated brief JSON files.")
    parser.add_argument("--ids", type=Path, help='JSON file with a "train_ids" list; every brief when omitted.')
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    chosen = set(json.loads(args.ids.read_text())["train_ids"]) if args.ids else None
    train = [
        _row(load_brief(path)) for path in sorted(args.briefs.glob("*.json")) if chosen is None or path.stem in chosen
    ]
    test = [_row(brief) for brief in list_briefs(TIER1_BRIEFS_DIR)]
    overlap = {row["id"] for row in train} & {row["id"] for row in test}
    if overlap:
        raise SystemExit(f"Tier 1 briefs in the train split: {sorted(overlap)}")
    DatasetDict(train=Dataset.from_list(train), test=Dataset.from_list(test)).save_to_disk(str(args.out))
    print(json.dumps({"train": len(train), "test": len(test), "out": str(args.out)}))


if __name__ == "__main__":
    main()
