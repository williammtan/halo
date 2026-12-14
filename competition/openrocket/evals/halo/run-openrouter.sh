#!/usr/bin/env bash
# Kimi K3.1 Pro on all 25 briefs through OpenRouter, with the settings of run.sh: no reasoning_effort (provider
# default), every turn's reasoning carried and saved, each model pinned to one provider. Kimi stays on Nebius, as in
# run-kimi.sh. The budget takes each response's exact prompt_tokens from the provider. A local tokenizer counts only the
# first prompt and the newest tool replies: DeepSeek V4.1 Flash's stands in for Kimi. Gemini 4 runs in agy
# (evals/agy/run.sh).
# The recorded runs could not grade in Baseten (HTTP 403: the key cannot mint sandbox tokens), so Halo's rewards are 0;
# the grades in evals/halo/graded/ come from flying each submitted design in the local OpenRocket app.
# Needs OPENROUTER_API_KEY and BASETEN_API_KEY in .env, and evals/halo/setup.sh run first.
# Usage: HALO_DIR=~/path/to/halo evals/halo/run-openrouter.sh [model ...]
set -euo pipefail
: "${HALO_DIR:?Set HALO_DIR to your Halo checkout}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$REPO/runs/halo
mkdir -p "$OUT"
set -a; . "$REPO/.env"; set +a
export OPENAI_API_KEY="$OPENROUTER_API_KEY"

run() {
  local model=$1 provider=$2 tokenizer=$3 name
  name=$(echo "$model" | tr '/' '_')
  # Start in the repo, with -P and the repo before HALO_DIR: stale halo_integration/ or openrocket_env/ copies in a
  # Halo checkout must not shadow this repo's, in this process or in the design server it starts.
  (cd "$REPO" && \
    HALO_EVAL_EXTRA_BODY="{\"provider\": {\"order\": [\"$provider\"], \"allow_fallbacks\": false}}" \
    PYTHONPATH="$REPO/evals/halo/shims:$REPO:$HALO_DIR" "$REPO/runs/halo-eval-venv/bin/python" -P -m halo_integration.evaluate \
      --episode_timeout 7200 --save_reasoning --env_type openrocket_competition \
      --dataset "$REPO/runs/halo-competition-tier1" --split test \
      --base_url https://openrouter.ai/api/v1 --model "$model" --num_examples 0 --num_samples 1 --max_workers 3 \
      --max_tokens 65536 --request_timeout 1800 --success_threshold 0.85 \
      --env_kwargs "{\"tokenizer_name\": \"$tokenizer\", \"grading_backend\": \"baseten\", \"baseten_pool_size\": 3, \"episode_token_limit\": 1048576, \"carry_reasoning\": true}" \
      --output_path "$OUT/$name.json" --save_trajectories "$OUT/$name.jsonl" > "$OUT/$name.log" 2>&1) \
    || { echo "$model FAILED (see $OUT/$name.log)"; return 1; }
  echo "$model finished: $(grep overall "$OUT/$name.log")"
}

models=("$@") pids=()
for spec in "moonshotai/kimi-k3.1-pro nebius/fp4 deepseek-ai/DeepSeek-V4.1-Flash-1017"; do
  set -- $spec
  if [ ${#models[@]} -eq 0 ] || [[ " ${models[*]} " == *" $1 "* ]]; then run "$1" "$2" "$3" & pids+=($!); fi
done
rc=0
# An empty array under set -u fails in bash 3.2 (macOS /bin/bash), so it expands only when set.
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || rc=1; done
exit $rc
