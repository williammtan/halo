"""Settings for the static benchmark viewer and its source manifests."""

import re
from pathlib import Path

SOURCE_ID_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?")
WINDOWS_DEVICE_NAME = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)", re.ASCII | re.IGNORECASE)
SOURCE_PATH_KINDS = {
    "designs": "directory",
    "transcripts": "directory",
    "instructions": "file",
    "notes": "file",
    "results": "file",
    "graded": "directory",
}
SOURCE_FIELDS = frozenset(("id", "label", "provider", "harness", *SOURCE_PATH_KINDS))
SOURCE_DIRECTORY_SUFFIXES = {"designs": ".json", "transcripts": ".jsonl", "graded": ".result"}
# Harnesses whose sources hold one design and one transcript per brief; Halo sources hold one results file.
TRANSCRIPT_HARNESSES = ("claude-code", "agy")
REQUIRED_SOURCE_PATHS = {**dict.fromkeys(TRANSCRIPT_HARNESSES, ("designs", "transcripts")), "halo": ("results",)}

# Each wind condition's flight keeps at most this many samples; event times are always kept.
MAX_SERIES_POINTS = 600

# Columns of the flight CSVs written by competition.evaluate that the viewer plots.
PLOTTED_COLUMNS = (
    "time_s",
    "altitude_m",
    "vertical_speed_mps",
    "speed_mps",
    "acceleration_mps2",
    "mach",
    "stability_cal",
    "thrust_n",
    "drag_n",
    "mass_kg",
    "x_m",
    "y_m",
    "angle_of_attack_deg",
)

# The flight's own name for the column holding each wind condition's centre of gravity and pressure.
CG_COLUMN = "cg_m"
CP_COLUMN = "cp_m"

# Tool names in Claude Code transcripts carry the MCP server's prefix.
MCP_TOOL_PREFIX = "mcp__openrocket-design__"
SUBMIT_TOOL = "submit_design"

# Statuses that count as a legal and safe flight on the leaderboard.
COMPLETED_STATUS = "completed"
NO_SUBMISSION_STATUS = "no_submission"

# A saved grade is a <brief>.result/ folder holding result.json, design.ork, one flight CSV per wind condition, and
# the rocket drawing. A complete one lets the viewer build without starting OpenRocket.
RESULT_SUFFIX = ".result"
RESULT_FILE = "result.json"
DESIGN_FILE = "design.ork"
ROCKET_DRAWING = "rocket.svg"

# Millimetres of margin around the rocket drawing.
RENDER_MARGIN_MM = 12.0

STATIC_DIR = Path(__file__).resolve().parents[1] / "viewer" / "static"
