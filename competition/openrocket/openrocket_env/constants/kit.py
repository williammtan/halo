"""Define the classroom kit, fixture paths, and approved part choices."""

from pathlib import Path
from typing import NotRequired, TypedDict

from openrocket_env.constants.egg_payload import (
    EGG_PAYLOAD_BODY,
    EGG_PAYLOAD_CATALOG,
    EGG_PAYLOAD_CONFIGURATIONS,
    EGG_PAYLOAD_FIXTURE,
    EGG_PAYLOAD_FLIGHTS,
    EGG_PAYLOAD_KIT,
    EGG_PAYLOAD_PARTS,
    FIXED_EGG_PAYLOAD_CONFIGURATIONS,
    FIXED_EGG_PAYLOAD_FLIGHTS,
    FIXED_EGG_PAYLOAD_KIT,
    FIXED_EGG_PAYLOAD_POSITION,
)
from openrocket_env.constants.native_presets import (
    NATIVE_PRESET_BODY,
    NATIVE_PRESET_CATALOG,
    NATIVE_PRESET_CONFIGURATIONS,
    NATIVE_PRESET_FIXTURES,
    NATIVE_PRESET_FLIGHTS,
    NATIVE_PRESET_KIT,
    NATIVE_PRESET_PARTS,
)

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_TASK = _DATA_DIR / "classroom-eggs-task.json"
NATIVE_PRESET_TASK = _DATA_DIR / "classroom-native-task.json"
STARTER_TASK = _DATA_DIR / "classroom-task.json"
FIXTURE = _DATA_DIR / "classroom-starter.ork"
KIT_NAME = "OpenRocket classroom starter"
FIXED_MOTOR_AND_PAYLOAD = "Use the fixed Estes A8-3 motor. Payload mass is 0 kg."


class _KitSlot(TypedDict):
    """Map a slot to an OpenRocket component and its approved options."""

    component: str
    options: dict[str, tuple[str, tuple[str, float] | None]]


SLOTS: dict[str, _KitSlot] = {
    "recovery_canopy": {
        "component": "Parachute",
        "options": {
            "nylon-canopy": ("Kit ripstop nylon canopy", None),
            "film-canopy": (
                "Kit film canopy",
                ("Polyethylene film, HDPE, 1.0 mil, bare", 0.0235),
            ),
        },
    },
    "shock_cord": {
        "component": "Shock cord",
        "options": {
            "round-cord": ("Kit round elastic cord", None),
            "flat-cord": (
                "Kit flat elastic cord",
                ("Elastic, flat, 1/8 in. width", 0.00205),
            ),
        },
    },
}
APPROVED_CONFIGURATIONS = (
    {"recovery_canopy": "nylon-canopy", "shock_cord": "round-cord"},
    {"recovery_canopy": "film-canopy", "shock_cord": "round-cord"},
    {"recovery_canopy": "nylon-canopy", "shock_cord": "flat-cord"},
)


class KitCatalog(TypedDict):
    """Describe the selectable parts and measured fixtures for a supported kit."""

    fixture: Path
    flight_table: Path
    parts: dict[str, dict[str, str]]
    configurations: tuple[dict[str, str], ...]
    preset_catalog: NotRequired[Path]
    body_tube: NotRequired[str]
    fixed_payload_position: NotRequired[str]


KIT_CATALOGS: dict[str, KitCatalog] = {
    KIT_NAME: {
        "fixture": FIXTURE,
        "flight_table": _DATA_DIR / "classroom-flights.json",
        "parts": {
            slot: {part: option[0] for part, option in entry["options"].items()} for slot, entry in SLOTS.items()
        },
        "configurations": APPROVED_CONFIGURATIONS,
    },
    NATIVE_PRESET_KIT: {
        "fixture": NATIVE_PRESET_FIXTURES,
        "flight_table": NATIVE_PRESET_FLIGHTS,
        "parts": NATIVE_PRESET_PARTS,
        "configurations": NATIVE_PRESET_CONFIGURATIONS,
        "preset_catalog": NATIVE_PRESET_CATALOG,
        "body_tube": NATIVE_PRESET_BODY,
    },
    EGG_PAYLOAD_KIT: {
        "fixture": EGG_PAYLOAD_FIXTURE,
        "flight_table": EGG_PAYLOAD_FLIGHTS,
        "parts": EGG_PAYLOAD_PARTS,
        "configurations": EGG_PAYLOAD_CONFIGURATIONS,
        "preset_catalog": EGG_PAYLOAD_CATALOG,
        "body_tube": EGG_PAYLOAD_BODY,
    },
    FIXED_EGG_PAYLOAD_KIT: {
        "fixture": EGG_PAYLOAD_FIXTURE,
        "flight_table": FIXED_EGG_PAYLOAD_FLIGHTS,
        "parts": NATIVE_PRESET_PARTS,
        "configurations": FIXED_EGG_PAYLOAD_CONFIGURATIONS,
        "preset_catalog": EGG_PAYLOAD_CATALOG,
        "body_tube": EGG_PAYLOAD_BODY,
        "fixed_payload_position": FIXED_EGG_PAYLOAD_POSITION,
    },
}
