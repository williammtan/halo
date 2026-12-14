"""Estimate the dollars a run.sh output folder has spent, from the output tokens it saved.

On generated briefs at Prime Intellect's price ($0.15/M input, $0.03/M cached input, $0.50/M output), an episode
costs about 2.35 times its output tokens at $0.50/M, cached and new input included (2.19-2.32 measured). A sample
without token counts (an episode that died) and a file being written while this runs are skipped, so the estimate
can only run low by those few episodes.

Usage: python3 estimate_spend.py <out dir>   (prints dollars, two decimals)
"""

import json
import sys
from pathlib import Path

OUTPUT_PRICE_PER_TOKEN = 0.5e-6
EPISODE_COST_PER_OUTPUT_COST = 2.35


def output_tokens(folder: Path) -> int:
    """Sum the output tokens every saved sample reports.

    Args:
        folder: A run.sh output folder.

    Returns:
        Total completion tokens over wave*/chunk-*.json.
    """
    total = 0
    for path in folder.glob("wave*/chunk-*.json"):
        try:
            rows = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for row in rows:
            for sample in row.get("samples") or []:
                total += (sample.get("stats") or {}).get("completion_tokens") or 0
    return total


def main() -> None:
    """Print the estimated spend of the folder given on the command line."""
    print(f"{output_tokens(Path(sys.argv[1])) * OUTPUT_PRICE_PER_TOKEN * EPISODE_COST_PER_OUTPUT_COST:.2f}")


if __name__ == "__main__":
    main()
