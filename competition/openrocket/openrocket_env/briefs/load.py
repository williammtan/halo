"""Read competition briefs from the bundled data directories."""

import json
import os
import re
from pathlib import Path

from openrocket_env.briefs.schema import Brief, validate_brief
from openrocket_env.constants.briefs import BRIEF_ID_PATTERN, EXTRA_BRIEF_DIRS_ENV, TIER1_BRIEFS_DIR
from openrocket_env.json_input import unique_fields

_BRIEF_ID = re.compile(BRIEF_ID_PATTERN)


def load_brief(path: Path) -> Brief:
    """Read and validate one brief file.

    Args:
        path: Path to a brief JSON file.

    Returns:
        The validated brief.

    Raises:
        ValueError: The brief is not valid JSON or breaks the brief format.
    """
    brief = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    errors = validate_brief(brief)
    if errors:
        raise ValueError(f"{path.name}: " + "; ".join(errors))
    if f"{brief['brief_id']}.json" != path.name:
        raise ValueError(f"{path.name}: the file name must match brief_id {brief['brief_id']!r}")
    return brief


def list_briefs(directory: Path = TIER1_BRIEFS_DIR) -> list[Brief]:
    """Load every brief in a directory, sorted by ID.

    Args:
        directory: Directory of brief JSON files.

    Returns:
        The validated briefs.
    """
    return [load_brief(path) for path in sorted(directory.glob("*.json"))]


def _brief_path(brief_id: str, directory: Path) -> Path:
    """Build the path of a brief file, refusing IDs that could leave the directory.

    Args:
        brief_id: The brief's slug.
        directory: Directory of brief JSON files.

    Returns:
        The path the brief would have.

    Raises:
        ValueError: The ID is not a brief slug.
    """
    # The slug check keeps IDs such as "../x" from naming a file outside the directory.
    if not isinstance(brief_id, str) or not _BRIEF_ID.match(brief_id):
        raise ValueError(f"Unknown brief {brief_id!r}.")
    return directory / f"{brief_id}.json"


def get_brief(brief_id: str, directory: Path = TIER1_BRIEFS_DIR) -> Brief:
    """Load one brief by its ID.

    Args:
        brief_id: The brief's slug.
        directory: Directory of brief JSON files.

    Returns:
        The validated brief.

    Raises:
        ValueError: No brief has this ID.
    """
    path = _brief_path(brief_id, directory)
    if not path.is_file():
        raise ValueError(f"Unknown brief {brief_id!r}.")
    return load_brief(path)


def brief_dirs() -> list[Path]:
    """List the directories brief lookups search: tier 1, then any named in OPENROCKET_EXTRA_BRIEF_DIRS.

    Returns:
        The directories, in search order.
    """
    extra = os.environ.get(EXTRA_BRIEF_DIRS_ENV, "")
    return [TIER1_BRIEFS_DIR, *(Path(part) for part in extra.split(os.pathsep) if part)]


def find_brief(brief_id: str) -> Brief:
    """Load a brief from tier 1 or from the extra brief directories.

    Args:
        brief_id: The brief's slug.

    Returns:
        The validated brief.

    Raises:
        ValueError: No brief has this ID, or more than one directory holds it.
    """
    matches = [path for path in (_brief_path(brief_id, d) for d in brief_dirs()) if path.is_file()]
    if not matches:
        raise ValueError(f"Unknown brief {brief_id!r}.")
    if len(matches) > 1:
        raise ValueError(f"Brief {brief_id!r} is in more than one directory: {', '.join(map(str, matches))}.")
    return load_brief(matches[0])
