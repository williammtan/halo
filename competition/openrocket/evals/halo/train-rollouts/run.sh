#!/usr/bin/env bash
# Inkling-2-Small at high reasoning effort on every brief in a folder, graded in Baseten. Inference goes through the
# Hugging Face router pinned to Prime Intellect (fp4, the leaderboard run's provider) unless BASE_URL, MODEL and
# KEY_VAR say otherwise. Settings otherwise match evals/halo/run-inkling-small.sh: every turn's reasoning carried and
# saved, 65,536 tokens per reply. No filtering: every rollout is kept, and nothing this script writes is ever deleted.
#
# Rollouts run in waves: wave k gives every brief its k-th rollout, so every brief has one rollout before any has two.
# Briefs run in chunks: one process per (wave, chunk) with the chunk's episodes in parallel, and one Baseten sandbox per
# process (Baseten allows 10 per organization, so keep PROCS at 9 or fewer). Halo writes results only when a process
# ends, so each (wave, chunk) is saved as soon as it finishes and a rerun skips finished ones. Chunk membership is fixed
# in chunks.jsonl, so briefs can be added to the folder while runs go on: a rerun puts new briefs in new chunks. A
# partial last chunk is only made with FLUSH=1.
#
# Needs the Halo eval venv (evals/halo/setup.sh), a Halo checkout at HALO_DIR, and HF_API_KEY and the Baseten key in .env.
#
# Usage: [WAVES=3] [CHUNK=16] [PROCS=5, or <out>/procs] [BUDGET=140] [FLUSH=1] [DRY=1 for a test without the eval] run.sh <briefs dir> <out dir>
# Output: <out>/wave<k>/<chunk>.{json,jsonl,log}; a failed attempt's log is kept as .log.failed-<time> and retried.
set -euo pipefail
export BUDGET=${BUDGET:-140}
export BRIEFS=$(cd "$1" && pwd) WAVES=${WAVES:-3} CHUNK=${CHUNK:-16} FLUSH=${FLUSH:-0}
PROCS=${PROCS:-5}
export BASE_URL=${BASE_URL:-https://router.huggingface.co/v1}
export MODEL=${MODEL:-thinkingmachines/Inkling-2-Small:primeintellect}
KEY_VAR=${KEY_VAR:-HF_API_KEY}
export HALO_DIR=${HALO_DIR:-$HOME/projects/halo-private}
export REPO=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$2/datasets"
export OUT=$(cd "$2" && pwd)
set -a; . "$REPO/.env"; set +a
export OPENAI_API_KEY="${!KEY_VAR}"
unset HALO_EVAL_EXTRA_BODY
cd "$REPO"

# Put every brief not yet in a chunk into new chunks, and save one dataset per chunk. A lock keeps overlapping passes
# from both appending new chunks.
exec {MANIFEST_FD}>"$OUT/manifest.lock"; flock "$MANIFEST_FD"
PYTHONPATH="$REPO" runs/halo-eval-venv/bin/python - <<'PY'
import json, os
from pathlib import Path
from datasets import Dataset, DatasetDict
from openrocket_env.briefs.load import list_briefs
from openrocket_env.briefs.render import render_prompt

out, chunk, flush = Path(os.environ["OUT"]), int(os.environ["CHUNK"]), os.environ["FLUSH"] == "1"
manifest = out / "chunks.jsonl"
chunks = [json.loads(line) for line in manifest.read_text().splitlines()] if manifest.exists() else []
assigned = {bid for c in chunks for bid in c["briefs"]}
new = [b for b in list_briefs(Path(os.environ["BRIEFS"])) if b["brief_id"] not in assigned]
added = 0
with manifest.open("a") as f:
    for start in range(0, len(new), chunk):
        part = new[start : start + chunk]
        if len(part) < chunk and not flush:
            break
        name = f"chunk-{len(chunks):04d}"
        rows = [{"id": b["brief_id"], "prompt": render_prompt(b), "answer": json.dumps(b)} for b in part]
        DatasetDict({"test": Dataset.from_list(rows)}).save_to_disk(str(out / "datasets" / name))
        record = {"chunk": name, "briefs": [b["brief_id"] for b in part]}
        f.write(json.dumps(record) + "\n")
        chunks.append(record)
        added += len(part)
print(f"{len(chunks)} chunks, {sum(len(c['briefs']) for c in chunks)} briefs; {len(new) - added} wait for a full chunk")
PY
exec {MANIFEST_FD}>&-

# Several passes may run at once (the driver starts one every few minutes so no slot idles while a pass waits on its
# slowest chunk). Three locks keep them consistent:
# - each (wave, chunk) has a lock directory holding its runner's pid, so two passes never run the same chunk; a lock
#   whose pid is gone is taken over;
# - chunk processes take one of N slot files with flock, so at most N run at once across every pass; N is read from
#   <out>/procs before each try, so it can be changed while runs go on;
# - a budget or key stop writes <out>/STOP, and every pass stops starting work.
acquire_slot() {
  mkdir -p "$OUT/slots"
  while true; do
    [ -e "$OUT/STOP" ] && return 1
    local n i
    n=$(cat "$OUT/procs" 2>/dev/null || echo "$PROCS")
    for i in $(seq 0 $((n - 1))); do
      exec {SLOT_FD}>"$OUT/slots/$i"
      if flock -n "$SLOT_FD"; then return 0; fi
      exec {SLOT_FD}>&-
    done
    sleep 15
  done
}

one() {
  local wave=$1 name=$2 dir=$OUT/wave$1
  local log=$dir/$name.log lock=$dir/$name.lock
  [ -e "$OUT/STOP" ] && exit 255
  [ -s "$dir/$name.json" ] && return 0
  mkdir -p "$dir"
  if ! mkdir "$lock" 2>/dev/null; then
    local owner
    owner=$(cat "$lock/pid" 2>/dev/null || true)
    if [ -n "$owner" ] && kill -0 "$owner" 2>/dev/null; then return 0; fi
    rm -rf "$lock"; mkdir "$lock" 2>/dev/null || return 0
  fi
  echo $$ > "$lock/pid"
  acquire_slot || { rm -rf "$lock"; exit 255; }
  if [ -s "$dir/$name.json" ]; then rm -rf "$lock"; return 0; fi
  # Budget guard: start nothing once the estimated spend (estimate_spend.py) reaches BUDGET. If the estimate cannot be
  # made, stop rather than spend blind.
  local spent
  spent=$(python3 "$REPO/evals/halo/train-rollouts/estimate_spend.py" "$OUT" 2>/dev/null)
  if [ -z "$spent" ] || python3 -c "import sys; sys.exit(0 if $spent >= ${BUDGET:-140} else 1)"; then
    echo "BUDGET: estimated spend '${spent:-unknown}' (cap \$${BUDGET:-140}), not starting wave$wave $name"; touch "$OUT/STOP"; rm -rf "$lock"; exit 255
  fi
  [ -e "$log" ] && mv "$log" "$log.failed-$(date +%s)"
  local size
  size=$(grep -F "\"$name\"" "$OUT/chunks.jsonl" | python3 -c 'import json,sys; print(len(json.loads(sys.stdin.read())["briefs"]))')
  if [ -n "${DRY:-}" ]; then
    # Test mode: stand in for the eval with a short sleep and an empty result.
    echo "start w$wave $name $(date +%s.%N)" >> "$OUT/dry.log"; sleep $((RANDOM % 4 + 1)); echo "end w$wave $name $(date +%s.%N)" >> "$OUT/dry.log"; echo "[]" > "$dir/$name.json"; echo "dry overall: ok" > "$log"; true
  else
    PYTHONPATH="$REPO/evals/halo/shims:$REPO:$HALO_DIR" "$REPO/runs/halo-eval-venv/bin/python" -P -m halo_integration.evaluate \
      --episode_timeout 7200 --save_reasoning --env_type openrocket_competition \
      --dataset "$OUT/datasets/$name" --split test \
      --base_url "$BASE_URL" --model "$MODEL" \
      --num_examples 0 --num_samples 1 --max_workers "$size" \
      --max_tokens 65536 --request_timeout 900 --success_threshold 0.85 \
      --env_kwargs "{\"tokenizer_name\": \"thinkingmachines/Inkling-2-Mini\", \"tokenizer_revision\": \"fcd43a4241eb71e9f56f5f4d4bb125438cc613d9\", \"grading_backend\": \"baseten\", \"baseten_pool_size\": 1, \"episode_token_limit\": 1048576, \"carry_reasoning\": true, \"reasoning_effort\": \"high\", \"extra_brief_dirs\": [\"$BRIEFS\"]}" \
      --output_path "$dir/$name.json" --save_trajectories "$dir/$name.jsonl" > "$log" 2>&1
  fi
  local rc=$?
  if [ $rc -eq 0 ]; then echo "$(date +%H:%M) wave$wave $name $(grep overall "$log")"
  else echo "$(date +%H:%M) wave$wave $name FAILED: $(grep -v '^\s*$' "$log" | tail -1 | cut -c1-200)"; fi
  rm -rf "$lock"
  # Out of credit or refused key: stop starting work everywhere. Nothing is deleted.
  if grep -qE "Error code: (401|402|403)" "$log"; then
    echo "STOPPING: $(grep -oE 'Error code: (401|402|403)[^}]{0,160}' "$log" | head -1)"; touch "$OUT/STOP"; exit 255
  fi
}
export -f one acquire_slot
# Every wave's chunks in one queue, wave by wave. Up to 9 runners per pass wait for slots; the slots bound the work.
for w in $(seq 1 "$WAVES"); do cut -d'"' -f4 "$OUT/chunks.jsonl" | sed "s/^/$w /"; done | xargs -P 9 -L1 bash -c 'one "$0" "$1"'
for w in $(seq 1 "$WAVES"); do echo "wave$w: $(ls "$OUT/wave$w"/*.json 2>/dev/null | wc -l) of $(wc -l < "$OUT/chunks.jsonl") chunks saved"; done
