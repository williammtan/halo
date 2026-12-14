#!/usr/bin/env bash
# Wait for a GRPO save to reach the volume, then score it on tier 1 with the limits of the Dec 12 SFT eval.
# Usage: HALO_DIR=/path/to/halo GRPO_RUN=<run-id> bash eval_when_saved.sh <step>
STEP="$1"; RUN="${GRPO_RUN:-1213-053253-0f251d}"
: "${HALO_DIR:?Set HALO_DIR to the Halo checkout}"
cd "$(dirname "$0")"
LOG="${EVAL_LOG_DIR:-logs}/grpo${STEP}-eval-loose.log"
mkdir -p "$(dirname "$LOG")"
for i in $(seq 1 120); do
  if uvx modal volume ls halo-rocket "runs/$RUN/output/checkpoint-$STEP" 2>/dev/null | grep -q trainer_state.json; then break; fi
  sleep 30
done
echo "$(date -u +%H:%M) checkpoint-$STEP is on the volume; launching the eval" >> "$LOG"
HALO_MODAL_GPU=B200 \
  uvx modal run --detach sft_eval.py --run "grpo-${RUN##*-}" --step "$STEP" --workers 25 \
  --checkpoint-dir "/mnt/halo/runs/$RUN/output/checkpoint-$STEP" >> "$LOG" 2>&1
