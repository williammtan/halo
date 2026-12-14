"""Grade, on this machine, the episodes whose Baseten grading failed (status worker_error).

The episode's own files are never changed. For each <chunk>.jsonl with worker_error episodes, the new grades go to
<chunk>.regrade.jsonl, one line per regraded episode: {"id", "sample_index", "competition_result"}. The grader is
FlightWorker, the same one grading_backend "local" uses, on the episode's saved brief and submitted design.
halo_integration.build_sft_dataset and summarize.py read these files in place of the failed grade.

Usage: OPENROCKET_APP=... python evals/halo/train-rollouts/regrade_worker_errors.py <run dir> [<run dir> ...]
"""

import json
import os
import sys
from pathlib import Path

from openrocket_env.constants.simulation import DEFAULT_APP
from openrocket_env.flight.worker import FlightWorker


def main() -> None:
    """Regrade every worker_error episode under the given run folders."""
    worker = FlightWorker(Path(os.environ.get("OPENROCKET_APP", DEFAULT_APP)))
    total = 0
    for folder in sys.argv[1:]:
        for path in sorted(Path(folder).glob("wave*/chunk-*.jsonl")):
            if path.name.endswith(".regrade.jsonl") or not path.with_suffix(".json").exists():
                continue
            out = path.with_name(path.stem + ".regrade.jsonl")
            done = set()
            if out.exists():
                done = {(r["id"], r["sample_index"]) for r in map(json.loads, out.read_text().splitlines())}
            with out.open("a") as f:
                for line in path.read_text().splitlines():
                    episode = json.loads(line)
                    if episode.get("type") != "episode":
                        continue
                    info = episode.get("info") or {}
                    if (info.get("competition_result") or {}).get("status") != "worker_error":
                        continue
                    key = (episode["id"], episode.get("sample_index", 0))
                    if key in done or not info.get("final_response"):
                        continue
                    result = worker.evaluate(info["competition_brief"], info["final_response"])
                    f.write(json.dumps({"id": key[0], "sample_index": key[1], "competition_result": result}) + "\n")
                    f.flush()
                    total += 1
                    print(path.parent.name, path.stem, key[0], result.get("status"), result.get("quality"), flush=True)
    print(f"regraded {total} episodes")


if __name__ == "__main__":
    main()
