"""Set the shared identifiers for interactive classroom drafts."""

from openrocket_env.constants.catalog import EDITOR_ROOT_ID
from openrocket_env.constants.egg_payload import FIXED_EGG_SLOT_PARENTS

DRAFT_TASK_FILENAME = "draft-task.json"
DRAFT_TASK_ENV = "OPENROCKET_DRAFT_TASK"
FINISH_TOOL = "finish"
CLASSROOM_MOTOR_MARKER = "classroom"
DRAFT_PARENT_TYPES = {"stage": EDITOR_ROOT_ID, "body_tube": "stage", **FIXED_EGG_SLOT_PARENTS}
