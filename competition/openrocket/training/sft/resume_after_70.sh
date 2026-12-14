#!/bin/bash
# Stops the first run right after its highest reachable save (80 if it lands before the 3780 s limit, else 70), then
# resumes from that save for the remaining steps.
export PATH=$HOME/.local/bin:$PATH
cd "$(dirname "$0")"
LOG=logs/sft-q073-800.log
ID=$(grep -aoE "ap-[A-Za-z0-9]+" $LOG | head -1)
save_time() { grep -aoE "^\[\+[0-9]+s\].*optimizer shards \(4 ranks\) to .*checkpoint-$1\$" $LOG | head -1 | sed -E 's/^\[\+([0-9]+)s\].*/\1/'; }
ended() { grep -aqE "^returncode|Traceback|Stopping app" $LOG; }
until [ -n "$(save_time 70)" ] || ended; do sleep 5; done
if [ -z "$(save_time 70)" ]; then echo "RUN ENDED BEFORE checkpoint-70"; tail -3 $LOG | cut -c1-200; exit 1; fi
T60=$(save_time 60); T70=$(save_time 70); T80=$((T70 + T70 - T60)); TARGET=70
echo "save 60 at ${T60}s, save 70 at ${T70}s, save 80 projected at ${T80}s (limit 3780s)"
if [ $((T80 + 25)) -lt 3780 ]; then
  echo "waiting for checkpoint-80"
  until [ -n "$(save_time 80)" ] || ended; do sleep 5; done
  [ -n "$(save_time 80)" ] && TARGET=80
fi
for i in $(seq 1 30); do
  uvx modal volume ls halo-rocket sft-runs/sft-q073-800/trainer/checkpoint-$TARGET 2>/dev/null | grep -q trainer_state.json && break; sleep 4
done
uvx modal volume ls halo-rocket sft-runs/sft-q073-800/trainer/checkpoint-$TARGET 2>/dev/null | grep -q trainer_state.json || { echo "checkpoint-$TARGET NOT COMPLETE ON VOLUME; leaving run alone"; exit 2; }
echo "checkpoint-$TARGET on volume at $(date -u +%H:%M:%S); stopping $ID"
uvx modal app stop -y $ID
for i in $(seq 1 40); do
  S=$(uvx modal app list --json 2>/dev/null | python3 -c "import sys,json; print([a['state'] for a in json.load(sys.stdin) if a.get('app_id')=='$ID'][0])")
  [ "$S" = "stopped" ] && break; sleep 5
done
echo "first run $S at $(date -u +%H:%M:%S); resuming from checkpoint-$TARGET"
HALO_DIR="${HALO_DIR:?a Halo checkout with halo_patches applied}" HALO_MODAL_GPU=B200 HALO_MODAL_CARDS=4 SFT_TIMEOUT=2700 uvx modal run --detach sft_run.py --name sft-q073-800 --dataset /mnt/halo/sft/q073-800 --max-steps 100 --accumulation 2 --interval 10 --no-evaluate --budget-s 2580 --resume > logs/sft-q073-800-resume.log 2>&1
echo "resume exit $? at $(date -u +%H:%M:%S)"
grep -aE "returncode|completed successfully|Traceback|train_runtime" logs/sft-q073-800-resume.log | tail -4 | cut -c1-200
