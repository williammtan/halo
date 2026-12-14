"""Define the two-egg classroom fixture and its approved presets."""

import json
from itertools import product
from pathlib import Path

from openrocket_env.constants.native_presets import NATIVE_PRESET_PARTS, OPENROCKET_PRESETS

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EGG_PAYLOAD_KIT = "OpenRocket two-egg classroom"
FIXED_EGG_PAYLOAD_KIT = "OpenRocket fixed two-egg classroom"
EGG_PAYLOAD_KITS = (EGG_PAYLOAD_KIT, FIXED_EGG_PAYLOAD_KIT)
EGG_PAYLOAD_FIXTURE = _DATA_DIR / "classroom-eggs.ork"
EGG_PAYLOAD_CATALOG = _DATA_DIR / "classroom-eggs-presets.json"
EGG_PAYLOAD_FLIGHTS = _DATA_DIR / "classroom-eggs-flights.zip"
FIXED_EGG_PAYLOAD_FLIGHTS = _DATA_DIR / "classroom-eggs-fixed-flights.zip"
EGG_PAYLOAD_COMPONENT = "Two eggs"
EGG_PAYLOAD_POSITION = "payload_position"
FIXED_EGG_PAYLOAD_POSITION = "middle"
FIXED_EGG_SLOT_PARENTS = {
    "nose_cone": "stage",
    "parachute": "body_tube",
    "launch_lug": "body_tube",
}
EGG_PAYLOAD_MASS_KG = 0.12
EGG_PAYLOAD_MOTOR = "Estes D12-3"
EGG_LIFTOFF_LIMIT_KG = 0.396
_CATALOG = json.loads(EGG_PAYLOAD_CATALOG.read_text(encoding="utf-8"))
_BODY = _CATALOG["reference_body"]
EGG_PAYLOAD_BODY = f"{_BODY['manufacturer']} {_BODY['part_number']}"
(EGG_PAYLOAD_BODY_PRESET_ID,) = (part_id for part_id, preset in OPENROCKET_PRESETS.items() if preset == _BODY)
EGG_PAYLOAD_POSITIONS_M: dict[str, float] = _CATALOG["payload_positions_m"]
EGG_PAYLOAD_PARTS = {
    **NATIVE_PRESET_PARTS,
    EGG_PAYLOAD_POSITION: {position: f"{position.title()} payload slot" for position in EGG_PAYLOAD_POSITIONS_M},
}

_FITTING_PRESETS = _CATALOG["fitting_preset_ids"]
EGG_PAYLOAD_CONFIGURATIONS = tuple(
    dict(zip(EGG_PAYLOAD_PARTS, selected, strict=True))
    for selected in product(*(_FITTING_PRESETS[slot] for slot in NATIVE_PRESET_PARTS), EGG_PAYLOAD_POSITIONS_M)
)
FIXED_EGG_PAYLOAD_CONFIGURATIONS = tuple(
    {slot: part for slot, part in design.items() if slot != EGG_PAYLOAD_POSITION}
    for design in EGG_PAYLOAD_CONFIGURATIONS
    if design[EGG_PAYLOAD_POSITION] == FIXED_EGG_PAYLOAD_POSITION
)
