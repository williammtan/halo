#!/usr/bin/env bash
# The recorded Kimi K3.1 Pro capability check: the first 3 briefs on Nebius Token Factory with reasoning carried.
# Kimi's tokenizer is not on Hugging Face, so DeepSeek V4.1 Flash's stands in for budget counting.
# Needs NEBIUS_TOKEN_FACTORY_API_KEY and BASETEN_API_KEY in .env, and evals/halo/setup.sh run first.
# Usage: HALO_DIR=~/path/to/halo evals/halo/run-kimi.sh
set -euo pipefail
: "${HALO_DIR:?Set HALO_DIR to your Halo checkout}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$REPO/runs/halo
mkdir -p "$OUT"
set -a; . "$REPO/.env"; set +a
export OPENAI_API_KEY="$NEBIUS_TOKEN_FACTORY_API_KEY"

# Start in the repo, with -P and the repo before HALO_DIR: stale halo_integration/ or openrocket_env/ copies in a Halo
# checkout must not shadow this repo's, in this process or in the design server it starts.
cd "$REPO"
PYTHONPATH="$REPO/evals/halo/shims:$REPO:$HALO_DIR" "$REPO/runs/halo-eval-venv/bin/python" -P -m halo_integration.evaluate \
  --episode_timeout 7200 --env_type openrocket_competition --dataset "$REPO/runs/halo-competition-tier1" --split test \
  --base_url https://api.tokenfactory.nebius.com/v1 --model moonshotai/Kimi-K3.1-Pro --num_examples 3 --num_samples 1 \
  --max_workers 3 --max_tokens 65536 --request_timeout 1800 --success_threshold 0.85 \
  --env_kwargs '{"tokenizer_name": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "grading_backend": "baseten", "baseten_pool_size": 3, "episode_token_limit": 1048576, "carry_reasoning": true}' \
  --output_path "$OUT/kimi-k3.1-pro.json" --save_trajectories "$OUT/kimi-k3.1-pro.jsonl" > "$OUT/kimi-k3.1-pro.log" 2>&1
echo "Kimi finished: $(grep overall "$OUT/kimi-k3.1-pro.log")"
