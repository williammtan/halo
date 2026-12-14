"""Set the read-only Parts Library paths and lookup limits."""

from pathlib import Path

_CATALOG_DIR = Path(__file__).resolve().parents[1] / "mcp" / "data"
EDITOR_CATALOG = _CATALOG_DIR / "openrocket-editor-24.12.json"
CATALOG_FIELDS_ARCHIVE = _CATALOG_DIR / "openrocket-catalog-fields.zip"
CATALOG_FIELDS_MEMBER = "catalog-fields.json"
CATALOG_PAGE_SIZE = 24
CATALOG_BATCH_SIZE = 24
EDITOR_SELECTION_ID = "editor"
EDITOR_ROOT_ID = "rocket"
PRESET_ID_PATTERN = r"preset-[0-9]{4}"
VARIANT_ID_PATTERN = rf"^(?:{EDITOR_SELECTION_ID}|{PRESET_ID_PATTERN})$"
PRESET_IDENTITY_FIELD_KEYS = frozenset({"Legacy", "Manufacturer", "PartNo", "Description"})

EDITOR_CONTROL_DESCRIPTIONS = {
    "stage": "A stage in the main assembly.",
    "booster": "A parallel stage in the editor.",
    "pod": "An attached group of components.",
    "nose_cone": "The frontmost exterior component.",
    "body_tube": "A tube in the main body.",
    "transition": "An exterior section between adjacent body sections.",
    "trapezoidal_fin_set": "A set of trapezoidal fins.",
    "elliptical_fin_set": "A set of elliptical fins.",
    "freeform_fin_set": "A set of fins with an editor-defined outline.",
    "tube_fin_set": "A set of fins made from tubes.",
    "rail_button": "A button-style launch guide component.",
    "launch_lug": "A tube-style launch guide component.",
    "inner_tube": "A tube inside another component.",
    "tube_coupler": "A connector between body tubes.",
    "centering_ring": "A ring between internal and surrounding components.",
    "bulkhead": "An internal partition.",
    "engine_block": "An internal stop component.",
    "parachute": "A canopy recovery component.",
    "streamer": "A strip recovery component.",
    "shock_cord": "A tether between parts of an assembly.",
    "mass_component": "A component that represents added mass.",
}
