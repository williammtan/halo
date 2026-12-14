"""Check the task and submission boundary without an OpenRocket installation."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from openrocket_env.constants.editor_controls import (
    ADD_EDITOR_PART,
    KEEP_EDITOR_PART,
    OPTIONAL_EDITOR_PRESET_TYPES,
)
from openrocket_env.constants.egg_payload import (
    EGG_PAYLOAD_BODY_PRESET_ID,
    FIXED_EGG_PAYLOAD_CONFIGURATIONS,
    FIXED_EGG_PAYLOAD_KIT,
)
from openrocket_env.constants.kit import DEFAULT_TASK, FIXED_MOTOR_AND_PAYLOAD, NATIVE_PRESET_TASK, STARTER_TASK
from openrocket_env.constants.native_presets import (
    NATIVE_PRESET_CONFIGURATIONS,
    NATIVE_PRESET_KIT,
    NATIVE_PRESET_PARTS,
    OPENROCKET_PRESETS,
)
from openrocket_env.constants.prompts import FIXED_EGG_PROMPT_BACKGROUND
from openrocket_env.environment import run_attempt
from openrocket_env.tasks import UnvalidatedLayoutError, load_task, model_task_fields, parse_task, validate_submission

STANDARD = {"recovery_canopy": "nylon-canopy", "shock_cord": "round-cord"}


def test_task_exposes_only_brief_and_approved_catalog() -> None:
    """Expose all allowed choices and hide simulation output from the model."""
    task = load_task(STARTER_TASK)
    assert task["target_peak_altitude_m"] == 50
    assert FIXED_MOTOR_AND_PAYLOAD in task["brief"]
    assert task["approved_configurations"] == [
        STANDARD,
        {"recovery_canopy": "film-canopy", "shock_cord": "round-cord"},
        {"recovery_canopy": "nylon-canopy", "shock_cord": "flat-cord"},
    ]
    assert set(task["submission_format"]["parts"]) == set(STANDARD)
    assert {"design", "peak_altitude_m", "warnings"}.isdisjoint(task)


def test_native_task_lists_all_presets_for_its_roles(tmp_path: Path) -> None:
    """Offer the raw parts inventory and reject assemblies that fail to fit."""
    path = NATIVE_PRESET_TASK
    task = load_task(path)
    assert task["kit"] == NATIVE_PRESET_KIT
    assert task["editable_parts"] == NATIVE_PRESET_PARTS
    assert len(task["approved_configurations"]) == 132
    outcome = subprocess.run(
        [sys.executable, "-B", "-m", "openrocket_env", "task", "--task", str(path)],
        cwd=tmp_path,
        capture_output=True,
        timeout=30,
        text=True,
        check=True,
    )
    visible = json.loads(outcome.stdout)
    assert visible == model_task_fields(task)
    assert visible["body_tube"] == "MPC T-25, 32530"
    assert "approved_configurations" not in visible

    source = json.loads(path.read_text())
    parts = NATIVE_PRESET_CONFIGURATIONS[0]
    fitting = {design["nose_cone"] for design in NATIVE_PRESET_CONFIGURATIONS}
    unusable = next(part for part in task["editable_parts"]["nose_cone"] if part not in fitting)
    assert set(visible["fitting_part_ids"]["nose_cone"]) == fitting
    assert unusable in visible["editable_parts"]["nose_cone"]
    with pytest.raises(ValueError, match="do not fit the fixed classroom fixture"):
        validate_submission(task, json.dumps({"parts": {**parts, "nose_cone": unusable}}))

    source["allowed_parts"]["nose_cone"] = [parts["nose_cone"]]
    limited = parse_task(json.dumps(source))
    assert len(limited["approved_configurations"]) == 22
    assert validate_submission(limited, json.dumps({"parts": parts})) == parts
    with pytest.raises(ValueError, match="approved part ID for nose_cone"):
        validate_submission(limited, json.dumps({"parts": {**parts, "nose_cone": unusable}}))
    with pytest.raises(ValueError, match="editable slot"):
        validate_submission(limited, json.dumps({"parts": STANDARD}))


def test_default_egg_task_publishes_fixed_payload_context(tmp_path: Path) -> None:
    """Publish the shared background and fixture context while rejecting overrides."""
    task = load_task(DEFAULT_TASK)
    assert task["kit"] == FIXED_EGG_PAYLOAD_KIT
    assert task["editable_parts"] == NATIVE_PRESET_PARTS
    outcome = subprocess.run(
        [sys.executable, "-B", "-m", "openrocket_env", "task"],
        cwd=tmp_path,
        capture_output=True,
        timeout=30,
        text=True,
        check=True,
    )
    visible = json.loads(outcome.stdout)
    assert visible == model_task_fields(task)
    assert visible["fixed_motor"] == "Estes D12-3"
    assert visible["fixed_payload_mass_kg"] == 0.12
    assert visible["fixed_payload_position"] == "middle"
    assert visible["background"] == FIXED_EGG_PROMPT_BACKGROUND
    assert next(iter(visible)) == "background"
    assert visible["submission_format"] == {"parts": dict.fromkeys(NATIVE_PRESET_PARTS, "part_id")}
    assert visible["body_tube_preset_id"] == EGG_PAYLOAD_BODY_PRESET_ID
    assert len(set(visible["optional_editor_controls"]) | set(visible["editable_parts"])) == 21
    assert visible["editable_parts"]["parachute"]["preset-3916"].endswith(" [incompatible]")
    assert {"approved_configurations", "kit", "peak_altitude_m", "task_id", "warnings"}.isdisjoint(visible)
    parts = FIXED_EGG_PAYLOAD_CONFIGURATIONS[0]
    assert validate_submission(task, json.dumps({"parts": parts})) == parts
    for override in ({"motor": "replacement"}, {"payload_mass_kg": 0.3}):
        with pytest.raises(ValueError, match="with a parts field"):
            validate_submission(task, json.dumps({"parts": parts, **override}))
    with pytest.raises(ValueError, match="editable slot"):
        validate_submission(task, json.dumps({"parts": {**parts, "payload_position": "aft"}}))


def test_editor_selections_require_an_exact_classroom_layout() -> None:
    """Accept choices for all controls and match only the measured layout."""
    task = load_task(DEFAULT_TASK)
    parts = FIXED_EGG_PAYLOAD_CONFIGURATIONS[0]
    retained = dict.fromkeys(OPTIONAL_EDITOR_PRESET_TYPES, KEEP_EDITOR_PART)
    retained["body_tube"] = EGG_PAYLOAD_BODY_PRESET_ID
    assert validate_submission(task, json.dumps({"parts": {**parts, **retained}})) == parts

    for control, preset_type in OPTIONAL_EDITOR_PRESET_TYPES.items():
        choice = ADD_EDITOR_PART
        if preset_type is not None:
            choice = next(
                part_id
                for part_id, preset in OPENROCKET_PRESETS.items()
                if preset["type"] == preset_type and part_id != EGG_PAYLOAD_BODY_PRESET_ID
            )
        with pytest.raises(UnvalidatedLayoutError, match="No validated classroom layout"):
            validate_submission(task, json.dumps({"parts": {**parts, control: choice}}))

    with pytest.raises(ValueError, match="listed editor option for body_tube"):
        validate_submission(
            task, json.dumps({"parts": {**parts, "stage": ADD_EDITOR_PART, "body_tube": parts["nose_cone"]}})
        )


def test_validate_explicit_fixture_placement() -> None:
    """Validate a parent annotation and keep the canonical preset selection."""
    task = load_task(DEFAULT_TASK)
    parts = FIXED_EGG_PAYLOAD_CONFIGURATIONS[0]
    choice = {"preset_id": parts["nose_cone"], "parent": "stage"}
    assert validate_submission(task, json.dumps({"parts": {**parts, "nose_cone": choice}})) == parts

    with pytest.raises(ValueError, match="Place nose_cone directly under stage"):
        misplaced = {**choice, "parent": "body_tube"}
        validate_submission(task, json.dumps({"parts": {**parts, "nose_cone": misplaced}}))

    with pytest.raises(ValueError, match="Specify preset_id and parent for nose_cone"):
        validate_submission(task, json.dumps({"parts": {**parts, "nose_cone": {"parent": "stage"}}}))

    with pytest.raises(ValueError, match="Select an approved part ID for nose_cone"):
        wrong_type = {**choice, "preset_id": parts["launch_lug"]}
        validate_submission(task, json.dumps({"parts": {**parts, "nose_cone": wrong_type}}))

    with pytest.raises(ValueError, match="Select a listed editor option for booster"):
        validate_submission(task, json.dumps({"parts": {**parts, "booster": "split"}}))


def test_unvalidated_editor_layout_stops_before_jvm_start(tmp_path: Path) -> None:
    """Record a layout outside the measured set without opening the worker."""
    task = load_task(DEFAULT_TASK)
    parts = {**FIXED_EGG_PAYLOAD_CONFIGURATIONS[0], "stage": ADD_EDITOR_PART}
    out = tmp_path / "attempt"
    result = run_attempt(task, json.dumps({"parts": parts}), out, tmp_path / "missing.app", score=True)
    assert result["status"] == "unvalidated_layout"
    assert result["reward"] == 0.0
    assert result["peak_altitude_m"] is None
    assert result["design"] is None
    assert not (out / "design.ork").exists()
    assert result == json.loads((out / "result.json").read_text())


def test_cli_lists_the_entire_builtin_catalog(tmp_path: Path) -> None:
    """Read every shipped part identity through the CLI without starting OpenRocket."""
    command = [sys.executable, "-B", "-m", "openrocket_env", "parts"]
    full = subprocess.run(command, cwd=tmp_path, capture_output=True, timeout=30, text=True, check=True)
    listing = json.loads(full.stdout)
    assert listing["openrocket_version"] == "24.12"
    presets = listing["presets"]
    assert len(presets) == 5228
    assert len({part["type"] for part in presets.values()}) == 11
    assert sum(row["legacy"] for row in presets.values()) == 1544
    filtered = subprocess.run(
        [*command, "--type", "NOSE_CONE"], cwd=tmp_path, capture_output=True, timeout=30, text=True, check=True
    )
    noses = json.loads(filtered.stdout)["presets"]
    assert len(noses) == 1252
    assert noses == {part_id: row for part_id, row in presets.items() if row["type"] == "NOSE_CONE"}


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("parts: [invalid json]", id="malformed"),
        pytest.param(json.dumps({"parts": {"shock_cord": "round-cord"}}), id="missing"),
        pytest.param(json.dumps({"parts": {**STANDARD, "recovery_canopy": "unknown"}}), id="unknown"),
        pytest.param(
            json.dumps({"parts": {"recovery_canopy": "film-canopy", "shock_cord": "flat-cord"}}),
            id="unapproved-combination",
        ),
        pytest.param(json.dumps({"parts": STANDARD, "motor": "override"}), id="motor-override"),
        pytest.param(json.dumps({"parts": STANDARD, "payload_mass_kg": 1}), id="payload-override"),
        pytest.param('{"parts": {"shock_cord":"round-cord", "shock_cord":"flat-cord"}}', id="duplicate"),
    ],
)
def test_invalid_submission_stops_before_jvm_start(raw: str, tmp_path: Path) -> None:
    """Record rejected part selections before checking the runtime path."""
    out = tmp_path / "attempt"
    result = run_attempt(load_task(STARTER_TASK), raw, out, tmp_path / "missing.app")

    assert result["status"] == "invalid_submission"
    assert result["design"] is None
    assert result["peak_altitude_m"] is None
    assert not (out / "design.ork").exists()
    assert result == json.loads((out / "result.json").read_text())


def test_worker_error_preserves_attempt_record(tmp_path: Path) -> None:
    """Keep a runtime failure record intact when the caller reuses its path."""
    task = load_task(STARTER_TASK)
    out = tmp_path / "attempt"
    app = tmp_path / "missing.app"
    result = run_attempt(task, json.dumps({"parts": STANDARD}), out, app)

    assert result["status"] == "worker_error"
    assert result["parts"] == STANDARD
    assert result["peak_altitude_m"] is None
    with pytest.raises(FileExistsError):
        run_attempt(task, "{}", out, app)
    assert result == json.loads((out / "result.json").read_text())


@pytest.mark.parametrize("source", ["file", "stdin"])
def test_malformed_utf8_writes_invalid_submission(source: str, tmp_path: Path) -> None:
    """Record a decoding failure from either CLI input source."""
    out = tmp_path / "attempt"
    command = [
        sys.executable,
        "-B",
        "-m",
        "openrocket_env",
        "run",
        "--out",
        str(out),
        "--openrocket-app",
        str(tmp_path / "missing.app"),
    ]
    invalid = b'{"parts":{"recovery_canopy":"nylon-canopy\xff","shock_cord":"round-cord"}}'
    stdin: bytes | None = invalid
    if source == "file":
        submission = tmp_path / "submission.json"
        submission.write_bytes(invalid)
        command.extend(["--submission", str(submission)])
        stdin = None

    outcome = subprocess.run(command, cwd=tmp_path, input=stdin, capture_output=True, timeout=30, check=False)
    assert outcome.returncode == 1, outcome.stderr
    record = json.loads((out / "result.json").read_text())
    assert record == json.loads(outcome.stdout)
    assert record["status"] == "invalid_submission"
    assert "utf-8" in record["error"]
    assert record["design"] is None
