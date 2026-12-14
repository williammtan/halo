"""Exercise the interactive draft through its public MCP stdio entry point."""

import asyncio
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from openrocket_env.constants.egg_payload import EGG_PAYLOAD_BODY_PRESET_ID, EGG_PAYLOAD_MASS_KG
from openrocket_env.constants.kit import DEFAULT_TASK
from openrocket_env.tasks import load_task


async def _call(session: ClientSession, tool: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call a draft tool and read its structured response.

    Args:
        session: Connected MCP session.
        tool: Name of a draft or catalog tool.
        arguments: Inputs sent to that tool.

    Returns:
        The successful response.
    """
    result = await session.call_tool(tool, arguments)
    assert not result.isError, result
    assert result.structuredContent is not None
    return result.structuredContent


def test_interactive_draft_over_stdio(tmp_path: Path) -> None:
    """Edit, repair, and commit a private draft through real stdio.

    Args:
        tmp_path: Working directory outside the checkout.
    """

    async def run() -> None:
        """Check both session isolation and the accepted draft lifecycle."""
        parameters = StdioServerParameters(
            command=sys.executable, args=["-m", "openrocket_env.mcp.interactive"], cwd=str(tmp_path)
        )
        parts = load_task(DEFAULT_TASK)["approved_configurations"][0]
        async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
            await session.initialize()
            tools = {tool.name: tool for tool in (await session.list_tools()).tools}
            assert tools["get_draft"].annotations is not None
            assert tools["get_draft"].annotations.readOnlyHint
            assert tools["add_component"].annotations is not None
            assert not tools["add_component"].annotations.readOnlyHint

            unknown = await session.call_tool("unknown_draft_tool")
            assert unknown.isError
            assert isinstance(unknown.content[0], types.TextContent)
            assert "Unknown classroom draft tool." in unknown.content[0].text

            empty = await _call(session, "get_draft")
            assert empty["components"] == []
            assert empty["payload"] == {"mass_kg": EGG_PAYLOAD_MASS_KG, "fixed": True}
            assert empty["motor"] is None
            assert not empty["ready"]
            assert (await session.call_tool("finish")).isError
            wrong_parent = {"parent_id": "rocket", "component": "body_tube", "variant_id": "editor"}
            assert (await session.call_tool("add_component", wrong_parent)).isError
            assert await _call(session, "get_draft") == empty

            stage = await _call(
                session, "add_component", {"parent_id": "rocket", "component": "stage", "variant_id": "editor"}
            )
            stage_id = stage["component"]["id"]
            body = await _call(
                session, "add_component", {"parent_id": stage_id, "component": "body_tube", "variant_id": "editor"}
            )
            body_id = body["component"]["id"]
            assert any("classroom body tube" in issue for issue in body["issues"])
            changed = await _call(
                session, "replace_component", {"component_id": body_id, "variant_id": EGG_PAYLOAD_BODY_PRESET_ID}
            )
            assert changed["component"]["id"] == body_id
            before_error = await _call(session, "get_draft")
            assert (
                await session.call_tool("replace_component", {"component_id": body_id, "variant_id": "preset-9999"})
            ).isError
            assert await _call(session, "get_draft") == before_error

            async with stdio_client(parameters) as other_streams, ClientSession(*other_streams) as other:
                await other.initialize()
                assert await _call(other, "get_draft") == empty
                other_stage = await _call(
                    other, "add_component", {"parent_id": "rocket", "component": "stage", "variant_id": "editor"}
                )
                other_stage_id = other_stage["component"]["id"]
                other_body = await _call(
                    other,
                    "add_component",
                    {"parent_id": other_stage_id, "component": "body_tube", "variant_id": "editor"},
                )
                removed = await _call(other, "remove_component", {"component_id": other_stage_id})
                assert removed["removed_ids"] == [other_stage_id, other_body["component"]["id"]]
                assert await _call(other, "get_draft") == empty
            assert await _call(session, "get_draft") == before_error

            for slot, preset_id in parts.items():
                await _call(
                    session,
                    "add_component",
                    {
                        "parent_id": stage_id if slot == "nose_cone" else body_id,
                        "component": slot,
                        "variant_id": preset_id,
                    },
                )
            selected = await _call(session, "set_motor", {"selected": True})
            assert selected["ready"]
            assert selected["issues"] == []
            extra = await _call(
                session, "add_component", {"parent_id": body_id, "component": "mass_component", "variant_id": "editor"}
            )
            assert not extra["ready"]
            assert (await session.call_tool("finish")).isError
            repaired = await _call(session, "remove_component", {"component_id": extra["component"]["id"]})
            assert repaired["ready"]

            assert await _call(session, "finish") == {"parts": parts}
            assert (await _call(session, "get_draft"))["finished"]
            assert (await session.call_tool("finish")).isError
            assert (await session.call_tool("set_motor", {"selected": False})).isError

    asyncio.run(run())
