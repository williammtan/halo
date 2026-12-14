"""Set the design JSON vocabulary, caps, and data paths for OpenRocket 24.12."""

from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "design"
MOTORS_FILE = _DATA_DIR / "motors.json"
MATERIALS_FILE = _DATA_DIR / "materials.json"
COMPONENT_FIELDS_FILE = _DATA_DIR / "component-fields.json"
PRESET_NODES_FILE = _DATA_DIR / "preset-nodes.zip"
PRESET_NODES_MEMBER = "preset-nodes.json"

# Value lists use OpenRocket 24.12's Java constant names in lower case.
SHAPES = ("conical", "ogive", "ellipsoid", "power", "parabolic", "haack")
FINISHES = (
    "rough",
    "roughunfinished",
    "unfinished",
    "normal",
    "smooth",
    "optimum",
    "polished",
    "finishpolished",
    "mirror",
)
CROSS_SECTIONS = ("square", "rounded", "airfoil")
TAB_OFFSET_FROM = ("top", "middle", "bottom")
MASS_TYPES = (
    "masscomponent",
    "altimeter",
    "flightcomputer",
    "deploymentcharge",
    "tracker",
    "payload",
    "recoveryhardware",
    "battery",
)
DESIGN_TYPES = ("original", "commercial_kit", "clone_kit", "upscale_kit", "downscale_kit", "modified_kit", "kit_bash")
REFERENCE_TYPES = ("nosecone", "maximum", "custom")
DEPLOY_EVENTS = ("launch", "ejection", "apogee", "altitude", "lower_stage_separation", "never")
SEPARATION_EVENTS = (
    "launch",
    "ignition",
    "burnout",
    "ejection",
    "upper_ignition",
    "altitude_ascending",
    "apogee",
    "altitude_descending",
    "never",
)
IGNITION_EVENTS = ("automatic", "launch", "ejection_charge", "burnout", "never")
CLUSTER_LAYOUTS = (
    "single",
    "double",
    "3-row",
    "4-row",
    "3-ring",
    "4-ring",
    "5-ring",
    "6-ring",
    "3-star",
    "4-star",
    "5-star",
    "6-star",
    "9-grid",
    "9-star",
)
CLUSTER_SIZES = {
    layout: (1 if layout == "single" else 2 if layout == "double" else int(layout[0])) for layout in CLUSTER_LAYOUTS
}

# JSON position words and the OpenRocket enum constants they select.
AXIAL_FROM = {"tip": "ABSOLUTE", "after": "AFTER", "top": "TOP", "middle": "MIDDLE", "bottom": "BOTTOM"}
RADIAL_FROM = {"coaxial": "COAXIAL", "center": "FREE", "surface": "RELATIVE", "surface_flush": "SURFACE"}
ANGLE_METHODS = {"relative": "RELATIVE", "fixed": "FIXED", "mirror_xy": "MIRROR_XY"}

# Shape parameter range per shape, from Transition.Shape; None means the shape takes no parameter.
SHAPE_PARAMETER_RANGES: dict[str, tuple[float, float] | None] = {
    "conical": None,
    "ogive": (0.0, 1.0),
    "ellipsoid": None,
    "power": (0.0, 1.0),
    "parabolic": (0.0, 1.0),
    "haack": (0.0, 1.0 / 3.0),
}
CLIPPABLE_SHAPES = ("ellipsoid", "power")

# OpenRocket's own hard limits, which it applies silently (FinSet.setFinCount, FinSet.MAX_CANT_RADIANS).
MAX_FIN_COUNT = 8
MAX_CANT_DEG = 15.0

# Benchmark caps on a design's size; a brief may tighten them.
MAX_DESIGN_CHARS = 32_768
MAX_COMPONENTS = 64
MAX_DEPTH = 6
MAX_STAGES = 3
MAX_INSTANCES = 8
MAX_FREEFORM_POINTS = 32
MAX_TEXT_CHARS = 200
PLUGGED_DELAY = "plugged"

# Relative tolerance when checking that OpenRocket kept each requested value.
READBACK_RELATIVE_TOLERANCE = 1e-9
READBACK_ABSOLUTE_TOLERANCE = 1e-12

# Page sizes for catalog searches served to the model; motor rows are one per thrust curve.
DESIGN_PAGE_SIZE = 40
# Motor rows cost the most context, and filters do the narrowing, so pages stay short.
MOTOR_PAGE_SIZE = 15
# Thrust-curve digests are shown, and accepted, by their first 8 hex characters; that prefix is
# unique across the OpenRocket 24.12 motor list (checked by the unit tests).
DIGEST_PREFIX_CHARS = 8

# Outside Halo, submit_design saves each accepted submission into this folder when the variable is set.
SUBMISSION_DIR_ENV = "OPENROCKET_SUBMISSION_DIR"

# Parts that only make sense inside their parent; couplers and inner tubes may stick out by design.
ENCLOSED_PARTS = frozenset(
    {"mass_component", "parachute", "streamer", "shock_cord", "bulkhead", "centering_ring", "engine_block"}
)

# Angles cross a degrees-to-radians conversion and OpenRocket's wrap into (-180°, 180°].
ANGLE_READBACK_TOLERANCE_RAD = 1e-9
