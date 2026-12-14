"""Set the Weight-Space Programming (WSP) designer net's feature scales, output ranges, and harness defaults.

The WSP harness lives in the root ``wsp`` package. Its net reads brief features and writes template outputs,
and every number that fixes their meaning is kept here so a weight author can read them in one place.
"""

from pathlib import Path

# Net shape: n_features -> HIDDEN -> HIDDEN -> n_outputs, tanh everywhere.
HIDDEN_UNITS = 64
WEIGHT_KEYS = ("W1", "b1", "W2", "b2", "W3", "b3")

# Feature scales. Each feature is (raw - center) / half_range, clipped to [-1, 1].
TARGET_LOG10_CENTER = 2.78  # log10(600 m)
TARGET_LOG10_HALF = 1.0
PAYLOAD_LOG10_CENTER = -0.82  # log10(0.15 kg)
PAYLOAD_LOG10_HALF = 1.3
CONTAINER_DIAMETER_HALF_M = 0.075  # 0 m -> -1, 0.15 m -> +1
IMPULSE_LOG2_FLOOR_NS = 2.5  # class A upper bound -> -1
IMPULSE_LOG2_SPAN = 14.0  # 2.5 * 2**14 = 40960 N·s (class O) -> +1
UNCAPPED_IMPULSE_NS = 40960.0
MASS_LOG10_CENTER = 0.18  # log10(1.5 kg)
MASS_LOG10_HALF = 1.5
UNCAPPED_LIFTOFF_MASS_KG = 50.0
MIN_LENGTH_HALF_M = 0.5  # 0 m -> -1, 1 m -> +1
MIN_BODY_DIAMETER_HALF_M = 0.075
LENGTH_TO_DIAMETER_HALF = 10.0  # 0 -> -1, 20 -> +1
LANDING_SPEED_CENTER_MPS = 6.0
LANDING_SPEED_HALF_MPS = 5.0
DEFAULT_LANDING_SPEED_MPS = 6.0
DEFAULT_MIN_STABILITY_CAL = 1.0
RAIL_EXIT_HALF_MPS = 15.0  # 0 m/s -> -1, 30 m/s -> +1
STABILITY_CENTER_CAL = 1.5
STABILITY_HALF_CAL = 1.5
# A length_percent stability basis is converted to calibers by assuming a fineness ratio of 10.
ASSUMED_FINENESS_FOR_PERCENT = 10.0

# Output ranges: (low, high, scale). "log" maps u in [-1, 1] geometrically, "lin" linearly.
OUTPUT_RANGES: dict[str, tuple[float, float, str]] = {
    "impulse_ns": (1.0, 40960.0, "log"),
    "burn_time_s": (0.3, 6.0, "log"),
    "body_diameter_m": (0.018, 0.2, "log"),
    "fineness": (6.0, 30.0, "log"),
    "nose_calibers": (1.5, 6.0, "lin"),
    "nose_shape_parameter": (0.0, 1.0, "lin"),
    "wall_fraction": (0.01, 0.05, "lin"),
    "fin_count": (3.0, 4.0, "lin"),
    "fin_root_calibers": (0.6, 2.5, "lin"),
    "fin_span_calibers": (0.4, 2.0, "lin"),
    "fin_tip_ratio": (0.0, 1.0, "lin"),
    "fin_sweep_ratio": (0.0, 1.5, "lin"),
    "fin_thickness_fraction": (0.03, 0.1, "lin"),
    "ballast_fraction": (0.0, 0.4, "lin"),
    "main_chute_m": (0.15, 3.5, "log"),
    "main_deploy_fraction": (0.0, 1.0, "lin"),
    "drogue_ratio": (0.1, 0.5, "lin"),
    "declared_fraction": (0.0, 1.0, "lin"),
    "upper_diameter_ratio": (1.0, 1.6, "lin"),
    "upper_length_calibers": (2.0, 8.0, "lin"),
}

# Fixed legal materials; the body material switches at TUBE_MATERIAL_SWITCH_M outer diameter.
LIGHT_TUBE_MATERIAL = "Cardboard"
HEAVY_TUBE_MATERIAL = "Fiberglass"
TUBE_MATERIAL_SWITCH_M = 0.07
LIGHT_TUBE_DENSITY_KG_M3 = 680.0  # LIGHT_TUBE_MATERIAL
HEAVY_TUBE_DENSITY_KG_M3 = 1850.0  # HEAVY_TUBE_MATERIAL
NOSE_MATERIAL = "Polystyrene"
HEAVY_NOSE_MATERIAL = "Fiberglass"
MOUNT_MATERIAL = "Kraft phenolic"
FIN_MATERIAL = "Plywood (birch)"
RING_MATERIAL = "Plywood (birch)"
CHUTE_MATERIAL = "Ripstop nylon"
LINE_MATERIAL = "Braided nylon (2 mm, 1/16 in)"
CORD_MATERIAL = "Braided nylon (3 mm, 1/8 in)"
FINISH = "normal"

# Geometry margins, in metres unless named otherwise.
MOUNT_CLEARANCE_M = 0.0004  # inner tube bore minus motor diameter
MOUNT_WALL_M = 0.0008
RING_GAP_M = 0.004  # body bore minus inner tube outer diameter, so centering rings exist
MIN_WALL_M = 0.0008
MOUNT_EXTRA_LENGTH_M = 0.01
MOTOR_BODY_EXTRA_M = 0.05  # aft body longer than the motor by at least this much
PAYLOAD_BORE_MARGIN_M = 0.001
STACK_MARGIN_M = 0.02
TWO_DIAMETER_MARGIN = 1.02  # factor over the brief's two_diameters minimums
LENGTH_MARGIN = 1.02
MIN_PAYLOAD_MARGIN = 1.02  # carried / required for a "min" payload rule
PAYLOAD_DENSITY_KG_M3 = 800.0  # sizes a non-egg payload's packed length
CHUTE_PACK_M3_PER_M2 = 0.0006  # packed volume per square metre of canopy
DEFAULT_MAIN_MIN_M = 100.0
DEFAULT_MAIN_MAX_M = 450.0

# Motor mask: thrust-curve types the template will fly, and the weight of the burn-time preference.
FLYABLE_MOTOR_TYPES = ("Single-use", "Reloadable")
BURN_TIME_WEIGHT = 0.25

# Harness files and defaults.
_ROOT = Path(__file__).resolve().parents[2]
WSP_DIR = _ROOT / "wsp"
FOLDS_FILE = WSP_DIR / "folds.json"
# Practice counts and reports go under runs/, which Git ignores.
RUNS_DIR = _ROOT / "runs" / "wsp"
BUDGET_FILE = RUNS_DIR / "practice-ledger.json"
# Exit code of ``python -m wsp practice`` when the ledger refuses the run. Argparse errors use 2.
PRACTICE_REFUSED_EXIT = 3
FOLD_COUNT = 5
FOLD_SEED = 20261206
DEFAULT_PRACTICE_BUDGET = 120
