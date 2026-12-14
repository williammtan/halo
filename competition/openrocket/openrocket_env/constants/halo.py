"""Set the Halo environment name, task data paths, and training targets."""

from pathlib import Path

from openrocket_env.constants.kit import FIXTURE

ENVIRONMENT_NAME = "openrocket_classroom"
FINALS_TASKS = FIXTURE.with_name("classroom-finals-v5.jsonl")
FINALS_PROMPTS = FIXTURE.with_name("classroom-finals-prompts-v5.json")
HALO_DATASET_DIR = Path("runs/halo-classroom-finals-mcp")
EPISODE_TOKEN_LIMIT = 65_536

# Competition track: live grading of free-form designs against tier 1 briefs.
COMPETITION_ENVIRONMENT_NAME = "openrocket_competition"
COMPETITION_DATASET_DIR = Path("runs/halo-competition-tier1")
# Overfit check: one tier 1 brief as the whole train split, to prove the training loop can learn it. A checkpoint
# from it must not be reported on that brief.
COMPETITION_OVERFIT_DATASET_DIR = Path("runs/halo-competition-overfit")

# A model that loses its plan between turns can repeat one tool call indefinitely. A repeated call is answered
# with a pointer to the earlier reply, and an episode ends after this many repeats in a row.
REPEAT_CALL_LIMIT = 12
