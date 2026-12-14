"""Describe the 21 controls in the OpenRocket 24.12 component menu."""

from openrocket_env.constants.native_presets import NATIVE_PRESET_PARTS, OPENROCKET_PRESET_IDS_BY_TYPE

KEEP_EDITOR_PART = "keep"
ADD_EDITOR_PART = "add"

EDITOR_CONTROL_PRESET_TYPES: dict[str, str | None] = {
    "stage": None,
    "booster": None,
    "pod": None,
    "nose_cone": "NOSE_CONE",
    "body_tube": "BODY_TUBE",
    "transition": "TRANSITION",
    "trapezoidal_fin_set": None,
    "elliptical_fin_set": None,
    "freeform_fin_set": None,
    "tube_fin_set": "BODY_TUBE",
    "rail_button": "RAIL_BUTTON",
    "launch_lug": "LAUNCH_LUG",
    "inner_tube": "BODY_TUBE",
    "tube_coupler": "TUBE_COUPLER",
    "centering_ring": "CENTERING_RING",
    "bulkhead": "BULK_HEAD",
    "engine_block": "ENGINE_BLOCK",
    "parachute": "PARACHUTE",
    "streamer": "STREAMER",
    "shock_cord": None,
    "mass_component": None,
}

OPTIONAL_EDITOR_PRESET_TYPES = {
    name: preset_type for name, preset_type in EDITOR_CONTROL_PRESET_TYPES.items() if name not in NATIVE_PRESET_PARTS
}

# The pinned export assigns consecutive IDs within each preset type.
OPTIONAL_EDITOR_CHOICES = {
    name: (
        f"{KEEP_EDITOR_PART} or {OPENROCKET_PRESET_IDS_BY_TYPE[preset_type][0]} "
        f"through {OPENROCKET_PRESET_IDS_BY_TYPE[preset_type][-1]}"
        if preset_type is not None
        else f"{KEEP_EDITOR_PART} or {ADD_EDITOR_PART}"
    )
    for name, preset_type in OPTIONAL_EDITOR_PRESET_TYPES.items()
}
