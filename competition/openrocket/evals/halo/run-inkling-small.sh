#!/usr/bin/env bash
# Inkling-2-Small at high reasoning effort on the 25 briefs through OpenRouter, pinned to Prime Intellect Flex, with
# run.sh's other settings: every turn's reasoning carried and saved, 65,536 tokens per reply. Flights are graded in
# Baseten sandboxes. Every other recorded Halo run uses its provider's default effort.
# Halo writes results only when a run ends, so each brief runs in its own process: finished briefs are kept, and a rerun
# skips them. Each process holds one sandbox, and Baseten allows 10 per organization, so keep PROCS at or below 10.
# Results go to runs/halo/inkling-2-small-high/<brief>.json and, once all 25 are in, runs/halo/inkling-2-small-high.json.
# Needs OPENROUTER_API_KEY and BASETEN_API_KEY in .env, and evals/halo/setup.sh run first.
# Usage: HALO_DIR=~/path/to/halo [PROCS=6] evals/halo/run-inkling-small.sh [brief ...]
set -euo pipefail
: "${HALO_DIR:?Set HALO_DIR to your Halo checkout}"
export HALO_DIR
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export REPO OUT=$REPO/runs/halo/inkling-2-small-high PY=$REPO/runs/halo-eval-venv/bin/python
mkdir -p "$OUT/datasets"
set -a; . "$REPO/.env"; set +a
export OPENAI_API_KEY="$OPENROUTER_API_KEY"
export HALO_EVAL_EXTRA_BODY='{"provider": {"order": ["primeintellect/flex"], "allow_fallbacks": false}}'
cd "$REPO"

"$PY" - <<'PY'
import os
from pathlib import Path

from datasets import DatasetDict, load_from_disk

out = Path(os.environ["OUT"]) / "datasets"
test = load_from_disk("runs/halo-competition-tier1")["test"]
for index, brief_id in enumerate(test["id"]):
    if not (out / brief_id).exists():
        DatasetDict({"test": test.select([index])}).save_to_disk(str(out / brief_id))
PY

one() {
  local id=$1
  [ -s "$OUT/$id.json" ] && return 0
  # Start in the repo, with -P and the repo before HALO_DIR, as in run.sh.
  if PYTHONPATH="$REPO/evals/halo/shims:$REPO:$HALO_DIR" "$PY" -P -m halo_integration.evaluate \
    --episode_timeout 7200 --save_reasoning --env_type openrocket_competition \
    --dataset "$OUT/datasets/$id" --split test \
    --base_url https://openrouter.ai/api/v1 --model thinkingmachines/inkling-2-small --num_examples 0 --num_samples 1 \
    --max_workers 1 --max_tokens 65536 --request_timeout 1800 --success_threshold 0.85 \
    --env_kwargs '{"tokenizer_name": "thinkingmachines/Inkling-2-Mini", "tokenizer_revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", "grading_backend": "baseten", "baseten_pool_size": 1, "episode_token_limit": 1048576, "carry_reasoning": true, "reasoning_effort": "high"}' \
    --output_path "$OUT/$id.json" --save_trajectories "$OUT/$id.jsonl" > "$OUT/$id.log" 2>&1
  then echo "$id $(grep overall "$OUT/$id.log")"
  else echo "$id FAILED (see $OUT/$id.log)"; fi
  # Out of credit: stop everything instead of recording empty episodes. xargs stops on exit status 255.
  if grep -q "Error code: 402" "$OUT/$id.log"; then rm -f "$OUT/$id.json" "$OUT/$id.jsonl"; echo "OUT OF CREDIT"; exit 255; fi
}
export -f one
if [ $# -gt 0 ]; then printf '%s\n' "$@"; else ls "$OUT/datasets"; fi | xargs -P "${PROCS:-6}" -I{} bash -c 'one {}'

"$PY" - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["OUT"])
saved = {path.stem: json.loads(path.read_text()) for path in out.glob("*.json")}
briefs = sorted(path.name for path in (out / "datasets").iterdir())
print(f"{len(saved)} of {len(briefs)} briefs saved")
if set(briefs) <= set(saved):
    rows = [row for brief in briefs for row in saved[brief]]
    Path(f"{out}.json").write_text(json.dumps(rows, indent=2))
    print(f"Wrote {out}.json")
PY
