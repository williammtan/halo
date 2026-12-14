"""Serve the read-only design catalog and validator over MCP stdio."""

import asyncio
import json
import os
from collections.abc import Callable
from typing import Any

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from openrocket_env.constants.design import SUBMISSION_DIR_ENV
from openrocket_env.mcp import design_tools

_SERVER = Server("openrocket-design-catalog")
_READ_ONLY = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
_TEXT = {"type": "string", "maxLength": 80}
# Numbers also arrive as text ("15"), which some models send; call_tool converts them.
_OFFSET = {"type": ["integer", "string"], "minimum": 0}
_NUMBER = {"type": ["number", "string"], "minimum": 0}
_COMPONENT = {"type": "string", "maxLength": 40, "description": "Component type, such as body_tube."}


def _types(schema: dict[str, Any]) -> list[str]:
    """List the JSON types a property schema allows.

    Args:
        schema: Property schema.

    Returns:
        Its types as a list.
    """
    kind = schema["type"]
    return list(kind) if isinstance(kind, list) else [kind]


def _numeric(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Convert numbers sent as text to numbers for the tool's numeric arguments.

    Args:
        name: Tool name.
        arguments: Validated arguments.

    Returns:
        The arguments with numeric text converted.

    Raises:
        ValueError: A numeric argument is text that is not a number.
    """
    tool = next(t for t, _ in _TOOLS if t.name == name)
    converted = dict(arguments)
    for key, value in arguments.items():
        kinds = _types(tool.inputSchema["properties"].get(key, {"type": "object"}))
        if isinstance(value, str) and ("number" in kinds or "integer" in kinds):
            try:
                number = float(value)
            except ValueError:
                raise ValueError(f"{key} must be a number, not {value!r}.") from None
            converted[key] = int(number) if "integer" in kinds and number.is_integer() else number
    return converted


def _tool(name: str, description: str, properties: dict[str, Any], required: tuple[str, ...] = ()) -> types.Tool:
    """Describe one read-only tool with a closed argument schema.

    Args:
        name: Tool name.
        description: One-line purpose.
        properties: JSON Schema properties of the arguments.
        required: Required argument names.

    Returns:
        The tool definition.
    """
    # Models often send null for an optional argument they mean to leave out, so optional ones accept null.
    nullable = {
        key: {**schema, "type": [*_types(schema), "null"]} if key not in required and "type" in schema else schema
        for key, schema in properties.items()
    }
    return types.Tool(
        name=name,
        description=description,
        annotations=_READ_ONLY,
        inputSchema={
            "type": "object",
            "properties": nullable,
            "required": list(required),
            "additionalProperties": False,
        },
    )


_TOOLS: tuple[tuple[types.Tool, Callable[..., dict[str, Any]]], ...] = (
    (
        _tool(
            "list_components", "List component types, or those allowed directly inside parent.", {"parent": _COMPONENT}
        ),
        design_tools.list_components,
    ),
    (
        _tool(
            "describe_component",
            "Describe every field and block of a component type, with units, ranges and defaults.",
            {"component": _COMPONENT},
            ("component",),
        ),
        design_tools.describe_component,
    ),
    (
        _tool(
            "list_materials",
            "List bulk, surface or line materials with densities.",
            {"kind": {"type": "string", "enum": ["bulk", "surface", "line"]}, "query": _TEXT, "offset": _OFFSET},
            ("kind",),
        ),
        design_tools.list_materials,
    ),
    (
        _tool(
            "search_motors",
            "Search motors by manufacturer, class letter, total impulse range, diameter, average thrust, length or name; "
            "one row per thrust curve, smallest impulse first, with its digest and delays.",
            {
                "manufacturer": _TEXT,
                "impulse_class": {"type": "string", "maxLength": 2},
                "min_total_impulse_ns": _NUMBER,
                "max_total_impulse_ns": _NUMBER,
                "diameter_mm": _NUMBER,
                "min_average_thrust_n": _NUMBER,
                "max_length_mm": _NUMBER,
                "query": _TEXT,
                "offset": _OFFSET,
            },
        ),
        design_tools.search_motors,
    ),
    (
        _tool(
            "get_motor",
            "Read every thrust curve of one motor; accepts the designation, common name, or designation without suffix.",
            {"manufacturer": _TEXT, "designation": _TEXT},
            ("manufacturer", "designation"),
        ),
        design_tools.get_motor,
    ),
    (
        _tool(
            "search_presets",
            "Search Parts Library presets for a component type.",
            {
                "component": _COMPONENT,
                "query": _TEXT,
                "min_diameter_m": _NUMBER,
                "max_diameter_m": _NUMBER,
                "offset": _OFFSET,
            },
            ("component",),
        ),
        design_tools.search_presets,
    ),
    (
        _tool(
            "get_preset",
            "Return a preset as a design JSON node ready to paste.",
            {"component": _COMPONENT, "preset_id": {"type": "string", "pattern": "^preset-[0-9]{4}$"}},
            ("component", "preset_id"),
        ),
        design_tools.get_preset,
    ),
    (
        _tool("get_rules", "Summarise the design format, nesting, value lists, rules and caps.", {}),
        design_tools.get_rules,
    ),
    (
        _tool(
            "validate_design",
            "Check a full submission's format and the brief's motor, staging and declared-target rules. It does not "
            "build or fly the rocket, so airframe, payload, stability and recovery limits are only checked when graded.",
            {
                "design": {
                    "type": ["object", "string"],
                    "description": "The submission object, or the same object as JSON text.",
                },
                "brief_id": {"type": "string", "maxLength": 80},
            },
            ("design", "brief_id"),
        ),
        design_tools.validate_design,
    ),
    (
        _tool(
            "submit_design",
            "Submit your final design. This ends the conversation; the design is flown and graded. Call it once.",
            {
                "design": {
                    "type": ["object", "string"],
                    "description": 'The full submission: {"rocket": {...}} plus declared_target_m if the brief asks.',
                },
                "brief_id": {"type": "string", "maxLength": 80},
            },
            ("design", "brief_id"),
        ),
        design_tools.submit_design,
    ),
)
# A harness outside Halo (OPENROCKET_SUBMISSION_DIR set) also hands the brief over through a tool.
if os.environ.get(SUBMISSION_DIR_ENV):
    _TOOLS += (
        (
            _tool(
                "get_brief",
                "Read the competition brief you are answering: the full task, limits and conditions.",
                {"brief_id": {"type": "string", "maxLength": 80}},
                ("brief_id",),
            ),
            design_tools.read_brief,
        ),
    )
_HANDLERS = {tool.name: handler for tool, handler in _TOOLS}


@_SERVER.list_tools()
async def list_tools() -> list[types.Tool]:
    """List the design catalog tools.

    Returns:
        Tool definitions with bounded, validated arguments.
    """
    return [tool for tool, _ in _TOOLS]


@_SERVER.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
    """Dispatch a schema-validated read request.

    Args:
        name: Tool name.
        arguments: Arguments validated by the MCP server.

    Returns:
        The tool's answer as compact JSON text.

    Raises:
        ValueError: The tool does not exist or its arguments are invalid.
    """
    handler = _HANDLERS.get(name)
    if handler is None:
        raise ValueError("Unknown design catalog tool.")
    present = {key: value for key, value in arguments.items() if value is not None}
    answer = handler(**_numeric(name, present))
    # Returning a dict would make the MCP library pretty-print it; whitespace costs the model context.
    return [types.TextContent(type="text", text=json.dumps(answer, separators=(",", ":"), ensure_ascii=False))]


async def _serve() -> None:
    """Serve requests on the process's standard streams."""
    async with stdio_server() as (reader, writer):
        await _SERVER.run(reader, writer, _SERVER.create_initialization_options())


def main() -> None:
    """Start the read-only design catalog server."""
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
