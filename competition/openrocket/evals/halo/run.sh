#!/usr/bin/env bash
# The recorded Halo runs: Qwen4-35B-A3B and Inkling-2-Mini on all 25 briefs through OpenRouter, each pinned to one
# provider, with every turn's reasoning carried back to the model and saved in the trajectories. Flights are graded
# in Baseten sandboxes. Results go to runs/halo/<model>.json; copy one to evals/halo/results/ to publish it.
# Needs OPENROUTER_API_KEY and BASETEN_API_KEY in .env, and evals/halo/setup.sh run first.
# Usage: HALO_DIR=~/path/to/halo evals/halo/run.sh
set -euo pipefail
: "${HALO_DIR:?Set HALO_DIR to your Halo checkout}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$REPO/runs/halo
mkdir -p "$OUT"
set -a; . "$REPO/.env"; set +a
export OPENAI_API_KEY="$OPENROUTER_API_KEY"

run() {
  local model=$1 provider=$2 kwargs=$3 name
  name=$(echo "$model" | tr '/' '_')
  # The shims stand in for GPU-only packages Halo imports at load time; no kernel runs in an eval.
  # Start in the repo, with -P and the repo before HALO_DIR: stale halo_integration/ or openrocket_env/ copies in a
  # Halo checkout must not shadow this repo's, in this process or in the design server it starts.
  (cd "$REPO" && \
    HALO_EVAL_EXTRA_BODY="{\"provider\": {\"order\": [\"$provider\"], \"allow_fallbacks\": false}}" \
    PYTHONPATH="$REPO/evals/halo/shims:$REPO:$HALO_DIR" "$REPO/runs/halo-eval-venv/bin/python" -P -m halo_integration.evaluate \
      --episode_timeout 7200 --save_reasoning --env_type openrocket_competition \
      --dataset "$REPO/runs/halo-competition-tier1" --split test \
      --base_url https://openrouter.ai/api/v1 --model "$model" --num_examples 0 --num_samples 1 --max_workers 3 \
      --max_tokens 65536 --request_timeout 1800 --success_threshold 0.85 --env_kwargs "$kwargs" \
      --output_path "$OUT/$name.json" --save_trajectories "$OUT/$name.jsonl" > "$OUT/$name.log" 2>&1)
  echo "$model finished: $(grep overall "$OUT/$name.log")"
}

run thinkingmachines/inkling-2-mini deepinfra/fp4 '{"tokenizer_name": "thinkingmachines/Inkling-2-Mini", "tokenizer_revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", "grading_backend": "baseten", "baseten_pool_size": 3, "episode_token_limit": 1048576, "carry_reasoning": true}' &
run qwen/qwen4-35b-a3b alibaba "{\"tokenizer_name\": \"$REPO/runs/tokenizers/qwen4-35b-a3b-compat\", \"grading_backend\": \"baseten\", \"baseten_pool_size\": 3, \"episode_token_limit\": 1048576, \"carry_reasoning\": true}" &
wait
