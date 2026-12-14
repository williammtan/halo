#!/usr/bin/env bash
# Score a GRPO save at thinking effort 0.99 with no working per-turn or episode cap.
# Usage: HALO_DIR=/path/to/halo GRPO_RUN=<run-id> bash eval_final_max.sh <step>
STEP="$1"; RUN="${GRPO_RUN:-1213-053253-0f251d}"
: "${HALO_DIR:?Set HALO_DIR to the Halo checkout}"
cd "$(dirname "$0")"
LOG="${EVAL_LOG_DIR:-logs}/grpo${STEP}-eval-max.log"
mkdir -p "$(dirname "$LOG")"
HALO_MODAL_GPU=B200 \
  uvx modal run --detach sft_eval.py --run "grpo-${RUN##*-}" --step "$STEP" --workers 25 \
  --checkpoint-dir "/mnt/halo/runs/$RUN/output/checkpoint-$STEP" \
  --effort 0.99 --max-tokens 131072 --request-timeout 3600 >> "$LOG" 2>&1
