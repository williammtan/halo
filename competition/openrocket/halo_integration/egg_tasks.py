"""Generate the one-shot two-egg classroom task specifications."""

import json
from collections.abc import Iterator
from math import ceil

from openrocket_env.constants.egg_payload import (
    FIXED_EGG_PAYLOAD_CONFIGURATIONS,
    FIXED_EGG_PAYLOAD_KIT,
)
from openrocket_env.constants.halo import FINALS_PROMPTS
from openrocket_env.constants.native_presets import NATIVE_PRESET_PARTS


def egg_task_specifications(*, finals: bool) -> Iterator[str]:
    """Render the chosen split from the checked-in tasks and inventory plan.

    Args:
        finals: Select the held-out finals schedule instead of training.

    Yields:
        One task JSON object per target and inventory.
    """
    plan = json.loads(FINALS_PROMPTS.read_text(encoding="utf-8"))
    inventories = plan["inventories"]
    prompts = plan["prompts"]
    if finals:
        schedule = [
            (inventory, target)
            for restriction, targets in plan["finals_targets_cm"].items()
            for target in targets
            for inventory in ("full-catalog", restriction)
        ]
    else:
        schedule = [
            (inventory, target) for inventory, targets in plan["training_targets_cm"].items() for target in targets
        ]
    fitting = {
        slot: sorted({design[slot] for design in FIXED_EGG_PAYLOAD_CONFIGURATIONS}) for slot in NATIVE_PRESET_PARTS
    }
    other = {slot: sorted(set(parts) - set(fitting[slot])) for slot, parts in NATIVE_PRESET_PARTS.items()}
    per_row = {
        slot: ceil(len(parts) / sum(slot not in inventories[name]["required_parts"] for name, _ in schedule))
        for slot, parts in other.items()
    }
    positions = dict.fromkeys(NATIVE_PRESET_PARTS, 0)
    templates = tuple(prompts.values()) if finals else (prompts["standard"],)
    split = "finals" if finals else "train"
    for index, (name, target_cm) in enumerate(schedule):
        inventory = inventories[name]
        required = inventory["required_parts"]
        allowed = {}
        for slot, parts in fitting.items():
            if slot in required:
                allowed[slot] = [required[slot]]
            else:
                start = positions[slot]
                stop = start + per_row[slot]
                allowed[slot] = sorted(parts + other[slot][start:stop])
                positions[slot] = stop
        target = target_cm / 100
        brief = templates[index % len(templates)].format(
            target_peak_altitude_m=target,
            kit_requirements=inventory["requirements"],
        )
        yield json.dumps(
            {
                "kit": FIXED_EGG_PAYLOAD_KIT,
                "task_id": f"openrocket-eggs-fixed-{split}-{target_cm}-{name}",
                "brief": brief,
                "target_peak_altitude_m": target,
                "allowed_parts": allowed,
            },
            separators=(",", ":"),
        )


def main() -> None:
    """Print the deterministic finals tasks in JSONL format."""
    for specification in egg_task_specifications(finals=True):
        print(specification)


if __name__ == "__main__":
    main()
