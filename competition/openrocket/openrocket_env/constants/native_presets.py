"""Load the stock preset choices for the fixed OpenRocket classroom fixture."""

import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from zipfile import ZipFile

from openrocket_env.constants.simulation import ENGINE_VERSION

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
NATIVE_PRESET_KIT = "OpenRocket classroom presets"
NATIVE_PRESET_FIXTURES = _DATA_DIR / "classroom-native-fixtures.zip"
NATIVE_PRESET_FLIGHTS = _DATA_DIR / "classroom-native-flights.json"
NATIVE_PRESET_CATALOG = _DATA_DIR / "classroom-native-presets.json"
OPENROCKET_PARTS_LIBRARY = _DATA_DIR / "openrocket-parts-library.zip"
NATIVE_PRESET_COMPONENTS = {
    "nose_cone": "Nose cone",
    "parachute": "Parachute",
    "launch_lug": "Launch lug",
}

_CATALOG = json.loads(NATIVE_PRESET_CATALOG.read_text(encoding="utf-8"))
_BODY = _CATALOG["reference_body"]
NATIVE_PRESET_BODY = f"{_BODY['manufacturer']} {_BODY['part_number']}"
with ZipFile(OPENROCKET_PARTS_LIBRARY) as _library:
    _parts_json = _library.read("presets.json")
OPENROCKET_PARTS_LIBRARY_SHA256 = _CATALOG["parts_library_sha256"]
if sha256(_parts_json).hexdigest() != OPENROCKET_PARTS_LIBRARY_SHA256:
    raise ValueError("The Parts Library differs from the one used to build the classroom fixtures.")
_PARTS_DATA = json.loads(_parts_json)
if _PARTS_DATA["openrocket_version"] != ENGINE_VERSION:
    raise ValueError("The Parts Library does not match the pinned OpenRocket version.")
OPENROCKET_PRESETS = _PARTS_DATA["presets"]
OPENROCKET_PRESET_IDS_BY_TYPE: dict[str, list[str]] = {}
for _preset_id, _preset in OPENROCKET_PRESETS.items():
    OPENROCKET_PRESET_IDS_BY_TYPE.setdefault(_preset["type"], []).append(_preset_id)
OPENROCKET_PRESET_TYPES = tuple(sorted(OPENROCKET_PRESET_IDS_BY_TYPE))
NATIVE_PRESET_PARTS = {
    slot: {
        part_id: f"{entry['manufacturer']} {entry['part_number']}"
        for part_id, entry in OPENROCKET_PRESETS.items()
        if entry["type"] == slot.upper()
    }
    for slot in NATIVE_PRESET_COMPONENTS
}
NATIVE_PRESET_CONFIGURATIONS = tuple(
    dict(zip(NATIVE_PRESET_COMPONENTS, choices, strict=True))
    for choices in product(*(_CATALOG["slots"][slot] for slot in NATIVE_PRESET_COMPONENTS))
)
