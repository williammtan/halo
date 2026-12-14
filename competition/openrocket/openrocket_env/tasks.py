"""Publish classroom tasks and validate one-shot part selections."""

import json
import sys
from pathlib import Path
from typing import TypedDict

from openrocket_env.constants.editor_controls import (
    ADD_EDITOR_PART,
    KEEP_EDITOR_PART,
    OPTIONAL_EDITOR_CHOICES,
    OPTIONAL_EDITOR_PRESET_TYPES,
)
from openrocket_env.constants.egg_payload import (
    EGG_PAYLOAD_BODY_PRESET_ID,
    EGG_PAYLOAD_KITS,
    EGG_PAYLOAD_MASS_KG,
    EGG_PAYLOAD_MOTOR,
    EGG_PAYLOAD_POSITION,
    FIXED_EGG_PAYLOAD_KIT,
    FIXED_EGG_SLOT_PARENTS,
)
from openrocket_env.constants.kit import KIT_CATALOGS, KIT_NAME
from openrocket_env.constants.native_presets import NATIVE_PRESET_KIT, OPENROCKET_PRESETS
from openrocket_env.constants.prompts import FIXED_EGG_PROMPT_BACKGROUND
from openrocket_env.constants.submission import MAX_SUBMISSION_CHARS
from openrocket_env.json_input import unique_fields


class Task(TypedDict):
    """Describe the validated task and its fitting configurations."""

    task_id: str
    brief: str
    target_peak_altitude_m: float
    kit: str
    editable_parts: dict[str, dict[str, str]]
    approved_configurations: list[dict[str, str]]
    submission_format: dict[str, dict[str, str]]


class UnvalidatedLayoutError(ValueError):
    """Report editor choices outside the validated classroom layouts."""


def load_task(path: Path) -> Task:
    """Load a brief and attach the choices the model can submit.

    Args:
        path: Path to a task JSON file for the classroom kit.

    Returns:
        The model-facing brief, catalog, and submission format.

    Raises:
        ValueError: The brief is invalid or permits no approved configuration.
    """
    return parse_task(path.read_text(encoding="utf-8"))


def parse_task(raw_task: str) -> Task:
    """Parse a task specification and attach the approved kit choices.

    Args:
        raw_task: JSON task specification from a trusted task author.

    Returns:
        The model-facing brief, catalog, and submission format.

    Raises:
        ValueError: The brief is invalid or permits no approved configuration.
    """
    source = json.loads(raw_task, object_pairs_hook=unique_fields)
    fields = {"task_id", "brief", "target_peak_altitude_m", "allowed_parts"}
    if not isinstance(source, dict) or set(source) - {"kit"} != fields:
        raise ValueError("Task needs task_id, brief, target_peak_altitude_m and allowed_parts, with an optional kit.")
    for field in ("task_id", "brief"):
        if not isinstance(source[field], str) or not source[field].strip():
            raise ValueError(f"Task {field} must be a nonempty string.")
    target = source["target_peak_altitude_m"]
    if type(target) not in (int, float) or not 0 < target <= sys.float_info.max:
        raise ValueError("Task target_peak_altitude_m must be a positive finite number.")

    kit = source.get("kit", KIT_NAME)
    if not isinstance(kit, str) or kit not in KIT_CATALOGS:
        raise ValueError("Task needs a supported kit name.")
    catalog = KIT_CATALOGS[kit]
    slots = catalog["parts"]
    allowed = source["allowed_parts"]
    if not isinstance(allowed, dict) or set(allowed) != set(slots):
        raise ValueError("Task allowed_parts must specify every kit slot.")
    options = {}
    for slot, parts in allowed.items():
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"Task needs at least one allowed part for {slot}.")
        available = slots[slot]
        if any(not isinstance(part, str) or part not in available for part in parts):
            raise ValueError(f"Task lists an unknown part for {slot}.")
        options[slot] = {part: available[part] for part in parts}

    configurations = [
        selection.copy()
        for selection in catalog["configurations"]
        if all(part in options[slot] for slot, part in selection.items())
    ]
    if not configurations:
        raise ValueError("Task must permit at least one approved kit configuration.")
    return {
        "task_id": source["task_id"],
        "brief": source["brief"],
        "target_peak_altitude_m": target,
        "kit": kit,
        "editable_parts": options,
        "approved_configurations": configurations,
        "submission_format": {
            "parts": {slot: "position_id" if slot == EGG_PAYLOAD_POSITION else "part_id" for slot in slots}
        },
    }


def model_task_fields(task: Task) -> dict[str, object]:
    """Publish the same task information for the CLI and Halo.

    Args:
        task: Validated classroom task with its allowed and fitting choices.

    Returns:
        The prompt fields with the fixed fixture details and fit information.
    """
    fields: dict[str, object] = dict(task)
    kit = task["kit"]
    catalog = KIT_CATALOGS[kit]
    if "body_tube" not in catalog:
        return fields
    del fields["approved_configurations"]
    fields["body_tube"] = catalog["body_tube"]
    fitting = {slot: {parts[slot] for parts in task["approved_configurations"]} for slot in task["editable_parts"]}
    if kit in EGG_PAYLOAD_KITS:
        fields["editable_parts"] = {
            slot: {
                part_id: label if part_id in fitting[slot] else f"{label} [incompatible]"
                for part_id, label in options.items()
            }
            for slot, options in task["editable_parts"].items()
        }
        fixed_context = {"fixed_motor": EGG_PAYLOAD_MOTOR, "fixed_payload_mass_kg": EGG_PAYLOAD_MASS_KG}
        if "fixed_payload_position" in catalog:
            return {
                "background": FIXED_EGG_PROMPT_BACKGROUND,
                **fixed_context,
                "fixed_payload_position": catalog["fixed_payload_position"],
                "body_tube": fields["body_tube"],
                "body_tube_preset_id": EGG_PAYLOAD_BODY_PRESET_ID,
                "optional_editor_controls": OPTIONAL_EDITOR_CHOICES.copy(),
                "slot_parents": FIXED_EGG_SLOT_PARENTS.copy(),
                "submission_format": task["submission_format"],
                "brief": task["brief"],
                "target_peak_altitude_m": task["target_peak_altitude_m"],
                "editable_parts": fields["editable_parts"],
            }
        fields.update(fixed_context)
    else:
        fields["fitting_part_ids"] = {slot: sorted(parts) for slot, parts in fitting.items()}
    return fields


def _editor_choice_matches_layout(control: str, choice: object) -> bool:
    """Validate an editor choice and check whether it keeps the classroom layout.

    Args:
        control: An optional component control from the editor menu.
        choice: Raw choice from the submitted parts object.

    Returns:
        Whether the choice retains the exact measured fixture component.

    Raises:
        ValueError: The choice is outside the allowed options for its control.
    """
    if choice == KEEP_EDITOR_PART:
        return True
    preset_type = OPTIONAL_EDITOR_PRESET_TYPES[control]
    if preset_type is None and choice == ADD_EDITOR_PART:
        return False
    if (
        preset_type is not None
        and isinstance(choice, str)
        and OPENROCKET_PRESETS.get(choice, {}).get("type") == preset_type
    ):
        return control == "body_tube" and choice == EGG_PAYLOAD_BODY_PRESET_ID
    raise ValueError(f"Select a listed editor option for {control}.")


def _required_part(slot: str, choice: object, options: dict[str, str], parent: str | None) -> str:
    """Read the submitted part ID and validate any explicit parent.

    Args:
        slot: Required classroom slot.
        choice: Submitted ID or an ID with its parent.
        options: Part IDs from the task inventory.
        parent: The fixed fixture parent, when the task accepts placement annotations.

    Returns:
        The canonical part ID used for the existing classroom layout.

    Raises:
        ValueError: The choice has an invalid shape, parent, or ID.
    """
    if parent is not None and isinstance(choice, dict):
        if choice.keys() != {"preset_id", "parent"}:
            raise ValueError(f"Specify preset_id and parent for {slot}.")
        if choice["parent"] != parent:
            raise ValueError(f"Place {slot} directly under {parent}.")
        choice = choice["preset_id"]
    if not isinstance(choice, str) or choice not in options:
        if slot == EGG_PAYLOAD_POSITION:
            raise ValueError("Select a listed payload position ID.")
        raise ValueError(f"Select an approved part ID for {slot}.")
    return choice


def validate_submission(task: Task, raw_submission: str) -> dict[str, str]:
    """Accept one complete selection of approved parts for the task.

    Args:
        task: Model-facing task returned by load_task.
        raw_submission: Submitted JSON text.

    Returns:
        The approved part ID for each editable slot.

    Raises:
        ValueError: The submission has an invalid shape, part, or combination.
        UnvalidatedLayoutError: A valid editor choice changes the measured layout.
    """
    if len(raw_submission) > MAX_SUBMISSION_CHARS:
        raise ValueError("Submission is too large. Send only the kit part choices.")
    submission = json.loads(raw_submission, object_pairs_hook=unique_fields)
    if not isinstance(submission, dict) or set(submission) != {"parts"}:
        raise ValueError("Submit exactly one JSON object with a parts field.")
    choices = submission["parts"]
    required = task["editable_parts"]
    optional = OPTIONAL_EDITOR_PRESET_TYPES if task["kit"] == FIXED_EGG_PAYLOAD_KIT else {}
    allowed = required.keys() | optional.keys()
    if not isinstance(choices, dict) or not required.keys() <= choices.keys() <= allowed:
        raise ValueError("Select one part for each editable slot.")
    slot_parents = FIXED_EGG_SLOT_PARENTS if task["kit"] == FIXED_EGG_PAYLOAD_KIT else {}
    parts = {
        slot: _required_part(slot, part, required[slot], slot_parents.get(slot))
        for slot, part in choices.items()
        if slot in required
    }
    matches_layout = [_editor_choice_matches_layout(slot, part) for slot, part in choices.items() if slot in optional]
    if not all(matches_layout):
        raise UnvalidatedLayoutError("No validated classroom layout matches the selected editor controls.")
    if parts not in task["approved_configurations"]:
        if task["kit"] in EGG_PAYLOAD_KITS:
            raise ValueError("The selection does not fit the two-egg fixture or lift with its fixed motor.")
        if task["kit"] == NATIVE_PRESET_KIT:
            raise ValueError("The selected presets do not fit the fixed classroom fixture.")
        raise ValueError("The selected parts do not form an approved kit configuration.")
    return parts
