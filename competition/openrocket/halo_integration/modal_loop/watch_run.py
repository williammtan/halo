"""Watch a started live-loop run and return when it ends, reaches a step count, or a time limit passes.

    python watch_run.py CALL_ID STEP_TARGET LIMIT_SECONDS

Prints one summary: whether the launch call is still running, the steps in the run's log on the volume (the trainer
commits it about every 10 minutes), recent rewards and timings, and any out-of-memory or peak-memory line.
"""

import ast
import json
import sys
import time

import modal  # ty: ignore[import-not-found]

KEYS = (
    "reward",
    "outcome/status_completed",
    "outcome/status_invalid_design",
    "outcome/quality",
    "episode/truncation_rate",
    "sampling/rows_over_cap_frac",
    "phase_time/rollout_s",
    "phase_time/micro_step_s",
    "grad_norm",
)


def read_log(volume: modal.Volume, run: str) -> str:
    """Read a run's training log from the volume.

    Args:
        volume: The volume that holds the runs.
        run: The run ID.

    Returns:
        The log text, or a short note when the trainer has not committed one yet.
    """
    try:
        return b"".join(volume.read_file(f"runs/{run}/train.log")).decode(errors="replace")
    except Exception as error:
        return f"(no log yet: {type(error).__name__})"


def main() -> None:
    """Poll the launch call and the run's log, then print one summary."""
    call_id, target, limit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    call = modal.FunctionCall.from_id(call_id)
    rendezvous = modal.Dict.from_name("halo-relay-rendezvous")
    volume = modal.Volume.from_name("halo-rocket")
    started, state, result, steps, text = time.time(), "running", None, [], ""
    while True:
        try:
            result = call.get(timeout=1)
            state = "finished"
        except Exception as error:
            if "Timeout" not in type(error).__name__:
                state, result = "failed", {"error": repr(error)[:1500]}
        run = (rendezvous.get("latest") or {}).get("run")
        text = read_log(volume, run) if run else ""
        steps = [line for line in text.splitlines() if line.startswith("{'loss'")]
        if state != "running" or len(steps) >= target or time.time() - started > limit:
            break
        time.sleep(60)
    print(
        json.dumps({"state": state, "run": run, "steps_logged": len(steps), "waited_s": round(time.time() - started)})
    )
    for index, line in enumerate(steps, 1):
        if index > len(steps) - 6:
            row = ast.literal_eval(line)
            print(index, {key.split("/")[-1]: row.get(key) for key in KEYS})
    for line in text.splitlines():
        if "peak allocated" in line or "OutOfMemory" in line or "out of memory" in line:
            print("MEMORY:", line[:330])
    if isinstance(result, dict):
        brief = {
            k: result.get(k) for k in ("run", "returncode", "gpu_peak_mib", "gpu_total_mib", "out_of_memory", "error")
        }
        print("RESULT:", json.dumps(brief)[:1500])
        if result.get("returncode"):
            print("TAIL:", *[t[:240] for t in (result.get("tail") or [])[-12:]], sep="\n  ")


if __name__ == "__main__":
    main()
