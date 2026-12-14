"""Render the shared classroom task prompt and compact preset options."""

import json
from itertools import groupby
from typing import cast

from openrocket_env.constants.egg_payload import (
    EGG_PAYLOAD_BODY_PRESET_ID,
    EGG_PAYLOAD_KIT,
    EGG_PAYLOAD_MASS_KG,
    FIXED_EGG_PAYLOAD_KIT,
)
from openrocket_env.constants.interactive import DRAFT_PARENT_TYPES
from openrocket_env.constants.native_presets import NATIVE_PRESET_KIT
from openrocket_env.constants.prompts import (
    FIXED_EGG_PROMPT_BACKGROUND,
    FIXED_EGG_PROMPT_INSTRUCTIONS,
    INTERACTIVE_PROMPT_INSTRUCTIONS,
)
from openrocket_env.tasks import Task, model_task_fields


def _compact_ids(preset_ids: set[str]) -> str:
    """Compress runs of consecutive stock preset numbers.

    Args:
        preset_ids: Task-valid IDs from the pinned Parts Library.

    Returns:
        Comma-separated numbers and inclusive ranges, with leading zeroes.
    """
    numbers = sorted(int(part_id.removeprefix("preset-")) for part_id in preset_ids)
    ranges = []
    for _, run in groupby(enumerate(numbers), key=lambda pair: pair[1] - pair[0]):
        values = [number for _, number in run]
        first, last = values[0], values[-1]
        ranges.append(f"{first:04d}" if first == last else f"{first:04d}-{last:04d}")
    return ", ".join(ranges)


def format_prompt(task: Task) -> str:
    """Render the brief, allowed options, and required submission format.

    Args:
        task: Validated classroom task with its allowed choices.

    Returns:
        The prompt shown before catalog access and final submission.
    """
    fields = model_task_fields(task)
    if task["kit"] == FIXED_EGG_PAYLOAD_KIT:
        editor_controls = cast(dict[str, str], fields["optional_editor_controls"])
        editor_options = "\n".join(f"{name} | {options}" for name, options in editor_controls.items())
        slot_parents = cast(dict[str, str], fields["slot_parents"])
        placements = "\n".join(f"{slot} | {parent}" for slot, parent in slot_parents.items())
        inventory = _preset_inventory(task)
        # Put the response example before the per-task text so all prompts share a prefix.
        submission_format = json.dumps(task["submission_format"], separators=(",", ":"))
        return (
            f"{fields['background']}\n\n"
            f"The fixed motor is {fields['fixed_motor']}. "
            f"The classroom body tube is {fields['body_tube']} ({fields['body_tube_preset_id']}). "
            f"The payload weighs {fields['fixed_payload_mass_kg']} kg "
            f"and stays in the {fields['fixed_payload_position']} slot.\n\n"
            f"Required slot parents\n{placements}\n\n"
            f"Optional editor controls\n{editor_options}\n\n"
            f"{FIXED_EGG_PROMPT_INSTRUCTIONS}\n{submission_format}\n\n"
            f"Task brief\n{task['brief']}\n"
            f"Target peak altitude is {task['target_peak_altitude_m']} m.\n\n"
            f"Valid preset numbers\n{inventory}"
        )
    if task["kit"] == EGG_PAYLOAD_KIT:
        return (
            "Submit one JSON object with a preset ID for each part and a payload position ID. "
            "Skip choices marked incompatible. Reply with JSON only.\n\n" + json.dumps(fields, separators=(",", ":"))
        )
    if task["kit"] == NATIVE_PRESET_KIT:
        return (
            "Submit one JSON object using the listed OpenRocket presets. "
            "Choose an assembly that fits the classroom layout. Reply with JSON only.\n\n" + json.dumps(fields)
        )
    return "Submit one JSON object using the approved kit choices below. Reply with JSON only.\n\n" + json.dumps(fields)


def _preset_inventory(task: Task) -> str:
    """Render the task's fitting preset IDs in compact ranges.

    Args:
        task: Validated classroom task with approved configurations.

    Returns:
        One line of valid preset numbers per editable slot.
    """
    return "\n".join(
        f"{slot} | {_compact_ids({parts[slot] for parts in task['approved_configurations']})}"
        for slot in task["editable_parts"]
    )


def format_interactive_prompt(task: Task) -> str:
    """Render the same task brief for the episode's interactive draft.

    Args:
        task: Validated fixed classroom task.

    Returns:
        The model-facing draft instructions and task inventory.

    Raises:
        ValueError: The task is outside the interactive classroom family.
    """
    if task["kit"] != FIXED_EGG_PAYLOAD_KIT:
        raise ValueError("Interactive mode requires a fixed two-egg classroom task.")
    placement = "\n".join(f"{slot} | {parent}" for slot, parent in DRAFT_PARENT_TYPES.items())
    return (
        f"{FIXED_EGG_PROMPT_BACKGROUND}\n\n"
        f"The draft starts with the fixed {EGG_PAYLOAD_MASS_KG} kg payload. "
        f"The classroom layout uses body tube {EGG_PAYLOAD_BODY_PRESET_ID}.\n\n"
        f"Required component parents\n{placement}\n\n"
        f"{INTERACTIVE_PROMPT_INSTRUCTIONS}\n\n"
        f"Task brief\n{task['brief']}\n"
        f"Target peak altitude is {task['target_peak_altitude_m']} m.\n\n"
        f"Valid preset numbers\n{_preset_inventory(task)}"
    )
