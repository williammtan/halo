"""Define the read-only Parts Library and serve local MCP tool bindings."""

import asyncio
from collections.abc import Callable
from typing import Any

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from openrocket_env.constants.catalog import CATALOG_BATCH_SIZE, PRESET_ID_PATTERN, VARIANT_ID_PATTERN
from openrocket_env.mcp.catalog import get_properties, list_components, list_variants, lookup_presets

_READ_ONLY = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
_COMPONENT = {"type": "string", "maxLength": 64}
_PARENT = {**_COMPONENT, "description": "ID of the direct parent component, or rocket for the root."}

ToolBinding = tuple[types.Tool, Callable[..., dict[str, Any]]]

CATALOG_TOOLS: tuple[ToolBinding, ...] = (
    (
        types.Tool(
            name="lookup_presets",
            description="Find Parts Library names for preset IDs.",
            annotations=_READ_ONLY,
            inputSchema={
                "type": "object",
                "properties": {
                    "preset_ids": {
                        "type": "array",
                        "items": {"type": "string", "pattern": rf"^{PRESET_ID_PATTERN}$"},
                        "minItems": 1,
                        "maxItems": CATALOG_BATCH_SIZE,
                    },
                },
                "required": ["preset_ids"],
                "additionalProperties": False,
            },
        ),
        lookup_presets,
    ),
    (
        types.Tool(
            name="list_components",
            description="List component types in the editor. Set parent to list its allowed direct children.",
            annotations=_READ_ONLY,
            inputSchema={"type": "object", "properties": {"parent": _PARENT}, "additionalProperties": False},
        ),
        list_components,
    ),
    (
        types.Tool(
            name="list_variants",
            description="List choices for a component. Set parent to check placement. Use next_offset to continue.",
            annotations=_READ_ONLY,
            inputSchema={
                "type": "object",
                "properties": {
                    "component": _COMPONENT,
                    "offset": {"type": "integer", "minimum": 0},
                    "parent": _PARENT,
                },
                "required": ["component"],
                "additionalProperties": False,
            },
        ),
        list_variants,
    ),
    (
        types.Tool(
            name="get_properties",
            description="Read properties for one component choice.",
            annotations=_READ_ONLY,
            inputSchema={
                "type": "object",
                "properties": {
                    "component": _COMPONENT,
                    "variant_id": {"type": "string", "pattern": VARIANT_ID_PATTERN},
                },
                "required": ["component", "variant_id"],
                "additionalProperties": False,
            },
        ),
        get_properties,
    ),
)


async def _serve(server: Server) -> None:
    """Serve one MCP tool session over the process's standard streams.

    Args:
        server: Configured MCP tool server.
    """
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def serve_stdio(name: str, tools: tuple[ToolBinding, ...], *, unknown_tool_message: str) -> None:
    """Serve schema-validated tool bindings on a local stdio connection.

    Args:
        name: Name reported during the MCP handshake.
        tools: Tool schemas and their handlers in discovery order.
        unknown_tool_message: Error shown when a requested tool is unavailable.
    """
    server = Server(name)
    handlers = {tool.name: handler for tool, handler in tools}

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        """List all available tools.

        Returns:
            Tool definitions in discovery order.
        """
        return [tool for tool, _ in tools]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a request after SDK schema validation.

        Args:
            name: Tool name.
            arguments: Keyword arguments validated by the MCP SDK.

        Returns:
            The tool's structured response.

        Raises:
            ValueError: The tool or requested operation is invalid.
        """
        handler = handlers.get(name)
        if handler is None:
            raise ValueError(unknown_tool_message)
        return handler(**arguments)

    asyncio.run(_serve(server))


def main() -> None:
    """Start the read-only catalog MCP server."""
    serve_stdio("openrocket-parts-library", CATALOG_TOOLS, unknown_tool_message="Unknown Parts Library tool.")
