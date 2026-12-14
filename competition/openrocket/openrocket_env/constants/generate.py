"""Set the ranges and archetypes the training-brief generator samples from.

Every range comes from the tier 1 briefs or from the limits that recur across rule books
(docs/METRIC_PROPOSAL.md, Appendix B), so a generated brief is a variation of a real contest structure.
"""

from openrocket_env.constants.briefs import FEET_TO_M

GENERATED_TIER = 3
GENERATOR_VERSION = "gen-v2"
GENERATED_ID_PREFIX = "gen"

# Archetype name -> (brief family, sampling weight, title shown to the model).
ARCHETYPES = {
    "school_egg": ("school_egg", 0.30, "School egg-lofting altitude challenge"),
    "university": ("university", 0.25, "University high-power altitude challenge"),
    "club": ("club", 0.25, "Club target-altitude contest"),
    "sporting_code": ("sporting_code", 0.20, "Sporting-code precision event"),
}

# Target ranges per archetype in metres (low, high); a probed target outside its range is redrawn.
TARGET_RANGE_M = {
    "school_egg_quail": (40.0, 180.0),
    "school_egg": (90.0, 330.0),
    "university": (600.0, 3300.0),
    "club": (250.0, 3700.0),
    "sporting_code": (80.0, 600.0),
}
# A constructive target is this fraction of a probe flight's apogee: ballast and drag can only lower it.
PROBE_TARGET_FRACTION = (0.55, 0.95)
# Rounding of a target in the units the brief shows.
TARGET_STEP_FT = 25.0
TARGET_STEP_M = 5.0

# Egg payloads, as tier 1 transcribes them.
HEN_EGG_MASS_KG = 0.059
HEN_EGG_DIAMETER_M = 0.045
QUAIL_EGG_MASS_KG = 0.01
STANDARD_PAYLOAD = {"mass_kg": 0.028, "diameter_m": 0.017, "length_m": 0.06}
# University payload envelopes (diameter, length) in metres, from the CanSat and CubeSat forms tier 1 uses.
PAYLOAD_ENVELOPES = {
    "CanSat": (0.066, 0.155),
    "1U CubeSat": (0.1414, 0.11),
    "2U CubeSat": (0.1414, 0.22),
    "3U payload unit": (0.1386, 0.298),
}
UNIVERSITY_PAYLOAD_KG = (0.4, 4.0)

# Motor caps: total impulse per NAR/TRA class (N s), by archetype.
SCHOOL_CLASSES_EGG = ("E", "F")
SCHOOL_CLASSES_QUAIL = ("B", "C")
UNIVERSITY_CLASSES = ("K", "L", "M", "O")
CLUB_CLASSES = ("F", "G", "H", "I", "J", "K", "L", "M", "N")
SPORTING_TOTAL_IMPULSE_NS = (160.0, 320.0)
SPORTING_MOTOR_IMPULSE_NS = 160.0
# Manufacturers whose model-rocket motors a school allow-list draws from.
SCHOOL_LIST_MANUFACTURERS = ("Estes", "AeroTech", "Quest", "Cesaroni Technology")
SCHOOL_LIST_SIZE = (6, 40)

# Launch rails (m) and tilts (deg) seen in tier 1.
RAILS_M = {
    "school_egg_quail": (0.6,),
    "school_egg": (1.0, 1.8288, 2.0),
    "university": (3.6576, 5.1816, 5.6388, 12.0),
    "club": (1.8288, 3.6576),
    "sporting_code": (1.0,),
}
RAIL_TILTS_DEG = {
    "school_egg_quail": (0.0,),
    "school_egg": (0.0, 0.0, 10.0),
    "university": (0.0, 5.0, 6.0),
    "club": (0.0,),
    "sporting_code": (0.0, 0.0, 10.0),
}
SITE_ALTITUDES_M = (0.0, 0.0, 0.0, 0.0, 300.0, 1381.7)
WIND_SETS_MPS = (
    (2.0, 5.0, 8.0),
    (2.0, 5.0, 8.0),
    (2.0, 5.0, 8.0),
    (5 * 0.44704, 10 * 0.44704, 15 * 0.44704, 20 * 0.44704),
)

# Safety limits seen in tier 1 (Appendix B).
EGG_LANDING_SPEED_MPS = 15 * FEET_TO_M
MODEL_LANDING_SPEED_MPS = 20 * FEET_TO_M
HIGH_POWER_LANDING_SPEEDS_MPS = (9.0, 11.0)
RAIL_EXIT_SPEEDS_MPS = (15.0, 18.0, 20.0, 25.0, 30.0)
THRUST_TO_WEIGHT_MINS = (5.0, 6.0)
STABILITY_MINS_CAL = (1.0, 1.5, 2.0)
DUAL_DEPLOY_MAIN_MAX_M = (300.0, 450.0, 457.0)
DUAL_DEPLOY_DROGUE_MPS = ((15.24, 45.72), (20.0, 40.0), (20.0, 50.0), (23.0, 46.0))

# Objective-kind mix per archetype, roughly tier 1's: (kind, weight).
OBJECTIVE_MIX = {
    "school_egg": (("point", 1.0),),
    "university": (("point", 0.75), ("declared", 0.25)),
    "club": (("point", 0.8), ("band", 0.2)),
    "sporting_code": (("point", 0.85), ("drawn", 0.15)),
}
BAND_HALF_WIDTH = (0.08, 0.12)
DECLARED_HALF_WIDTH = (0.15, 0.25)
DRAW_STEP_M = 5.0

# Decontamination: a candidate this close to a tier 1 brief is dropped.
DECONTAMINATION_TARGET_FRACTION = 0.10
DECONTAMINATION_IMPULSE_FRACTION = 0.10

# Words a mission may not use: tier 1 found models anchoring on scored-looking requirements that are not
# scored (flight-time windows, egg survival). Matched case-insensitively as whole words or phrases.
UNSCORED_MISSION_TERMS = (
    "seconds",
    "duration",
    "flight time",
    "hang time",
    "time aloft",
    "crack",
    "cracked",
    "uncracked",
    "unbroken",
    "intact",
    "survive",
    "survives",
    "survival",
    "undamaged",
    "points",
    "penalty",
)

# Mission prose by an LLM (Claude Sonnet 5.5 through the Message Batches API).
PROSE_MODEL = "claude-sonnet-5-5"
PROSE_MAX_TOKENS = 2048
PROSE_ATTEMPTS = 2
