"""Serve one interactive classroom draft through local MCP stdio."""

import os
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from mcp import types

from openrocket_env.constants.catalog import VARIANT_ID_PATTERN
from openrocket_env.constants.interactive import DRAFT_TASK_ENV, FINISH_TOOL
from openrocket_env.constants.kit import DEFAULT_TASK
from openrocket_env.mcp.draft import ClassroomDraft
from openrocket_env.mcp.server import CATALOG_TOOLS, ToolBinding, serve_stdio
from openrocket_env.tasks import load_task

_ID = {"type": "string", "maxLength": 64}
_VARIANT = {"type": "string", "pattern": VARIANT_ID_PATTERN}


def _tool(
    name: str, description: str, properties: dict[str, Any], *, read_only: bool = False, destructive: bool = False
) -> types.Tool:
    """Describe a draft tool with explicit argument and effect metadata.

    Args:
        name: Tool name.
        description: Model-facing purpose and any ordering constraints.
        properties: Required argument schemas.
        read_only: Whether the tool only reads draft state.
        destructive: Whether the tool can remove draft nodes.

    Returns:
        The MCP discovery record.
    """
    return types.Tool(
        name=name,
        description=description,
        annotations=types.ToolAnnotations(readOnlyHint=read_only, destructiveHint=destructive, openWorldHint=False),
        inputSchema={
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    )


def _draft_tools(draft: ClassroomDraft) -> tuple[ToolBinding, ...]:
    """Bind the edit tools to the draft owned by this process.

    Args:
        draft: Private draft for the connected MCP client.

    Returns:
        Tool schemas and handlers, in discovery order.
    """
    return (
        (_tool("get_draft", "Read the draft, its component IDs, and readiness.", {}, read_only=True), draft.get_draft),
        (
            _tool(
                "add_component",
                "Place a catalog selection under a draft component ID. Use rocket for the root.",
                {"parent_id": _ID, "component": _ID, "variant_id": _VARIANT},
            ),
            draft.add_component,
        ),
        (
            _tool(
                "replace_component",
                "Change the catalog variant of an existing draft component.",
                {"component_id": _ID, "variant_id": _VARIANT},
            ),
            draft.replace_component,
        ),
        (
            _tool(
                "remove_component",
                "Remove a draft component and all of its children.",
                {"component_id": _ID},
                destructive=True,
            ),
            draft.remove_component,
        ),
        (
            _tool("set_motor", "Set or clear the classroom motor marker.", {"selected": {"type": "boolean"}}),
            draft.set_motor,
        ),
        (
            _tool(FINISH_TOOL, "Commit a ready draft. Call this tool on its own after editing.", {}),
            draft.finish,
        ),
    )


def main() -> None:
    """Start a draft for a trusted classroom task and serve it on stdio.

    Raises:
        ValueError: The task cannot use the interactive classroom draft.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, default=Path(os.environ.get(DRAFT_TASK_ENV, str(DEFAULT_TASK))))
    draft = ClassroomDraft(load_task(parser.parse_args().task))
    serve_stdio(
        "openrocket-classroom-draft",
        CATALOG_TOOLS + _draft_tools(draft),
        unknown_tool_message="Unknown classroom draft tool.",
    )


if __name__ == "__main__":
    main()
