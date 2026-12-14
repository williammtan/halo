"""Set the competition brief vocabulary, impulse classes, and benchmark defaults."""

from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TIER1_BRIEFS_DIR = _DATA_DIR / "briefs" / "tier1"
TIER1_WITNESS_DIR = TIER1_BRIEFS_DIR / "witnesses"
# Generated training briefs (tier 3); they never share an ID with a tier 1 brief.
TRAIN_BRIEFS_DIR = _DATA_DIR / "briefs" / "train"
TRAIN_WITNESS_DIR = TRAIN_BRIEFS_DIR / "witnesses"
# Extra brief folders (os.pathsep-separated) that brief lookups search after tier 1, for tools serving
# generated briefs. Only where a brief is found changes; no tool reply does.
EXTRA_BRIEF_DIRS_ENV = "OPENROCKET_EXTRA_BRIEF_DIRS"
BRIEF_ID_PATTERN = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"

FEET_TO_M = 0.3048
POUND_TO_KG = 0.45359237
FOOT_POUND_TO_J = 1.3558179483314004
STANDARD_GRAVITY = 9.80665

BRIEF_FAMILIES = ("school_egg", "university", "club", "sporting_code")
OBJECTIVE_KINDS = ("point", "band", "declared", "drawn")
PAYLOAD_KINDS = ("eggs", "quail_eggs", "standard_payload", "mass")
PAYLOAD_MASS_RULES = ("exact", "min")
RECOVERY_DEVICES = ("parachute", "parachute_or_streamer", "any")
STABILITY_BASES = ("calibers", "length_percent")
VERIFICATION_LEVELS = ("rule_book", "secondary", "unverified")
PERMISSIONS = ("overrides", "custom_materials", "manual_drag", "reference_length", "custom_delays")

# Upper total-impulse bound of each NAR/TRA motor class, in newton-seconds.
IMPULSE_CLASS_MAX_NS = {
    "A": 2.5,
    "B": 5.0,
    "C": 10.0,
    "D": 20.0,
    "E": 40.0,
    "F": 80.0,
    "G": 160.0,
    "H": 320.0,
    "I": 640.0,
    "J": 1280.0,
    "K": 2560.0,
    "L": 5120.0,
    "M": 10240.0,
    "N": 20480.0,
    "O": 40960.0,
}

# Benchmark defaults fill gaps where a rule book is silent; every brief lists the ones it uses.
DEFAULT_MIN_STABILITY_CAL = 1.0
DEFAULT_EGG_LANDING_SPEED_MPS = 15 * FEET_TO_M
DEFAULT_MODEL_LANDING_SPEED_MPS = 20 * FEET_TO_M
DEFAULT_HIGH_POWER_LANDING_SPEED_MPS = 11.0
DEFAULT_WIND_SPEEDS_MPS = (2.0, 5.0, 8.0)
DEFAULT_TURBULENCE_INTENSITY = 0.1
DEFAULT_TIME_STEP_S = 0.05
DEFAULT_MAX_TIME_S = 1200.0
DEFAULT_MAX_MACH = 1.0

# Quality: closeness falls in a straight line to zero at this fraction off target.
QUALITY_ZERO_FRACTION = 0.30
SOLVED_QUALITY = 0.85

# Training reward: once Quality's line has fallen to the tail level, closeness follows a gentler line that
# reaches zero at the tail end, so a legal and safe design far from its target still has a slope to climb.
REWARD_TAIL_LEVEL = 0.2
REWARD_TAIL_END_FRACTION = 1.0
