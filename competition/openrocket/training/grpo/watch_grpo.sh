#!/usr/bin/env bash
# Second watcher for the GRPO run, independent of the launch log stream: polls Modal for the app's state, reads the
# trainer log from the volume, and mirrors each finished save to this machine (keeping the newest three).
HERE="$(cd "$(dirname "$0")" && pwd)"
LOG="${GRPO_LOG:-$HERE/logs/grpo-main.log}"
OUT="${GRPO_WATCH_LOG:-$HERE/logs/grpo-watch.log}"
MIRROR="${GRPO_MIRROR:-$HERE/ckpt-mirror}"
APP_ID="${GRPO_APP_ID:?set GRPO_APP_ID to the Modal app id of the run}"
# The run lives in the workspace whose token the rocket repo's .env holds.
[ -f "$HERE/../../.env" ] && { set -a; . <(grep -E '^(MODAL_TOKEN_ID|MODAL_TOKEN_SECRET)=' "$HERE/../../.env"); set +a; }
mkdir -p "$MIRROR" "$(dirname "$OUT")"
say() { echo "$(date -u +%H:%M) $*" >> "$OUT"; }
last_step=""
while true; do
  run=$(grep -o 'GRPO_LAUNCH run=[^ ]*' "$LOG" | tail -1 | cut -d= -f2)
  state=$(uvx modal app list --json 2>/dev/null | python3 -c "
import json,sys
apps=[a for a in json.load(sys.stdin) if a.get('app_id')=='$APP_ID']
print(apps[0].get('state','?') if apps else 'missing')" 2>/dev/null)
  [ -z "$state" ] && state=unknown
  if [ "$state" != "ephemeral (detached)" ] && [ "$state" != "unknown" ]; then
    say "WATCH_APP_STATE $state"
  fi
  if [ -n "$run" ]; then
    saves=$(uvx modal volume ls halo-rocket "runs/$run/output" 2>/dev/null | grep -o 'checkpoint-[0-9]*' | sort -t- -k2 -n | uniq)
    for save in $saves; do
      [ -d "$MIRROR/$run/$save" ] && continue
      if uvx modal volume ls halo-rocket "runs/$run/output/$save" 2>/dev/null | grep -q trainer_state.json; then
        mkdir -p "$MIRROR/$run"
        if uvx modal volume get halo-rocket "runs/$run/output/$save" "$MIRROR/$run/" >/dev/null 2>&1; then
          say "WATCH_SAVE mirrored $save ($(du -sh "$MIRROR/$run/$save" | cut -f1)), disk free $(df -h --output=avail / | tail -1 | tr -d ' ')"
          ls -d "$MIRROR/$run"/checkpoint-* | sort -t- -k3 -n | head -n -3 | xargs -r rm -rf
        else
          rm -rf "$MIRROR/$run/$save"; say "WATCH_SAVE failed to mirror $save"
        fi
      fi
    done
  fi
  # A stream that has gone quiet for 25 minutes means a hang or a dead log stream.
  age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
  [ "$age" -gt 1500 ] && say "WATCH_QUIET launch log silent for ${age}s"
  if [ "$state" = "stopped" ]; then say "WATCH_DONE app stopped"; exit 0; fi
  sleep 180
done
