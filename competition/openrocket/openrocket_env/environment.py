"""Record a single submission and its OpenRocket outcome."""

import json
from pathlib import Path

from openrocket_env.constants.simulation import ENGINE_VERSION, SCENARIO
from openrocket_env.flight_table import flight_metadata
from openrocket_env.scoring import score_attempt
from openrocket_env.simulator import open_worker, simulate_design
from openrocket_env.tasks import Task, UnvalidatedLayoutError, validate_submission


def run_attempt(
    task: Task, raw_submission: str | bytes, output: Path, app: Path, *, score: bool = False
) -> dict[str, object]:
    """Validate one submission and write its final run record.

    Args:
        task: Model-facing task returned by load_task.
        raw_submission: Submitted JSON text or UTF-8 bytes.
        output: New directory for the attempt artifacts.
        app: Path to the OpenRocket 24.12 app bundle.
        score: Include the altitude reward in the run record.

    Returns:
        The same outcome record written to result.json.

    Raises:
        FileExistsError: The output already exists and may contain an earlier attempt.
    """
    output.mkdir(parents=True, exist_ok=False)
    result: dict[str, object] = {
        "task_id": task["task_id"],
        "kit": task["kit"],
        "scenario": SCENARIO,
        "engine_version": ENGINE_VERSION,
        "fixture_sha256": None,
        "parts": None,
        "design": None,
        "peak_altitude_m": None,
        "warnings": [],
        "error": None,
    }
    try:
        if isinstance(raw_submission, bytes):
            raw_submission = raw_submission.decode("utf-8")
        parts = validate_submission(task, raw_submission)
        result["parts"] = parts
    except UnvalidatedLayoutError as error:
        result.update(status="unvalidated_layout", error=str(error))
    except (ValueError, RecursionError) as error:
        result.update(status="invalid_submission", error=str(error))
    else:
        try:
            result.update(flight_metadata(task["kit"]))
            with open_worker(app) as helper:
                outcome = simulate_design(helper, parts, output / "design.ork", kit=task["kit"])
            result.update(outcome)
        except Exception as error:
            try:
                detail = str(error)
            except RuntimeError:
                # JPype can require a live JVM to format a Java exception.
                detail = "Exception details are unavailable."
            result.update(status="worker_error", error=f"{type(error).__name__}: {detail}")
            if (output / "design.ork").is_file():
                result["design"] = "design.ork"

    if score:
        result.update(score_attempt(task["target_peak_altitude_m"], result))

    staged = output / ".pending-result.json"
    staged.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(output / "result.json")
    return result
