#!/usr/bin/env bash
# Drive run.sh over a generation folder's final/ briefs while generation is still adding briefs. Every 5 minutes it
# starts a pass in the background, at most 3 at once. Passes share the slot pool and the chunk locks, so a slow chunk
# never idles the other slots and no chunk runs twice. Until every candidate is probed and every probed brief has its
# mission, passes run waves 1-2 on full chunks. Then a final pass with FLUSH=1 runs all 3 waves, so wave 3 is the one a
# budget stop cuts short; a last pass retries anything that failed meanwhile. Stops when <out>/STOP appears (budget or
# a refused key).
#
# Usage: drive.sh <generation dir> [<out dir>, default <generation dir>/inkling-small-high]
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
G=$(cd "$1" && pwd)
OUT=${2:-$G/inkling-small-high}
RUN=$REPO/evals/halo/train-rollouts/run.sh
mkdir -p "$OUT"
pids=()
while true; do
  [ -e "$OUT/STOP" ] && { echo "$(date +%H:%M) STOP marker found: no new passes"; break; }
  alive=(); for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done; pids=("${alive[@]}")
  candidates=$(ls "$G/candidates" | wc -l); probed=$(ls "$G/probed" | wc -l); final=$(ls "$G/final" | wc -l)
  logged=$(wc -l < "$G/probe_log.jsonl")
  if [ "$logged" -ge "$candidates" ] && [ "$probed" -eq "$final" ]; then
    echo "$(date +%H:%M) generation done ($final briefs): final pass, waves 1-3"
    FLUSH=1 WAVES=3 "$RUN" "$G/final" "$OUT"; echo "$(date +%H:%M) final pass exit $?"
    wait
    [ -e "$OUT/STOP" ] || { FLUSH=1 WAVES=3 "$RUN" "$G/final" "$OUT"; echo "$(date +%H:%M) retry pass exit $?"; }
    echo "$(date +%H:%M) driver finished"; break
  fi
  if [ ${#pids[@]} -lt 3 ]; then
    echo "$(date +%H:%M) $final of $probed probed briefs final, $logged of $candidates probed: new pass, waves 1-2 (${#pids[@]} running)"
    WAVES=2 "$RUN" "$G/final" "$OUT" & pids+=($!)
  fi
  sleep 300
done
wait
