"""Exercise the pinned editor hierarchy through a real MCP session."""

import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from openrocket_env.constants.catalog import CATALOG_BATCH_SIZE, EDITOR_SELECTION_ID
from openrocket_env.constants.editor_controls import EDITOR_CONTROL_PRESET_TYPES
from openrocket_env.constants.egg_payload import FIXED_EGG_SLOT_PARENTS
from openrocket_env.constants.native_presets import OPENROCKET_PRESETS


def test_read_only_catalog_mcp(tmp_path: Path) -> None:
    """Read components, selections, and properties in three distinct steps.

    Args:
        tmp_path: Working directory outside the checkout for the stdio server.
    """

    async def read_catalog() -> None:
        """Use the same stdio tool protocol as the rollout client."""
        parameters = StdioServerParameters(command=sys.executable, args=["-m", "openrocket_env.mcp"], cwd=str(tmp_path))
        async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            assert {tool.name for tool in tools} == {
                "list_components",
                "list_variants",
                "get_properties",
                "lookup_presets",
            }
            assert all(tool.annotations and tool.annotations.readOnlyHint for tool in tools)

            index = (await session.call_tool("list_components")).structuredContent
            assert index is not None
            families = index["components"]
            assert {family["id"] for family in families} == set(EDITOR_CONTROL_PRESET_TYPES)
            assert len(families) == 21
            names = {family["id"]: family["name"] for family in families}
            assert names["booster"] == "Boosters"
            assert names["trapezoidal_fin_set"] == "Trapezoidal"
            assert names["tube_fin_set"] == "Tube Fins"

            root = await session.call_tool("list_components", {"parent": "rocket"})
            assert not root.isError
            assert root.structuredContent is not None
            assert [entry["id"] for entry in root.structuredContent["components"]] == ["stage"]
            for component, parent in FIXED_EGG_SLOT_PARENTS.items():
                allowed = await session.call_tool("list_components", {"parent": parent})
                assert not allowed.isError
                assert allowed.structuredContent is not None
                assert component in {entry["id"] for entry in allowed.structuredContent["components"]}
                variants = await session.call_tool("list_variants", {"component": component, "parent": parent})
                assert not variants.isError
                assert variants.structuredContent is not None
                assert variants.structuredContent["variants"]

            leaf = await session.call_tool("list_components", {"parent": "trapezoidal_fin_set"})
            assert not leaf.isError
            assert leaf.structuredContent is not None
            assert leaf.structuredContent["components"] == []
            assert (await session.call_tool("list_variants", {"component": "nose_cone", "parent": "body_tube"})).isError
            assert (await session.call_tool("list_components", {"parent": "unknown"})).isError

            for family in families:
                component = family["id"]
                assert family["name"]
                assert family["description"]
                assert "fields" not in family
                variants = (await session.call_tool("list_variants", {"component": component})).structuredContent
                assert variants is not None
                editor = variants["variants"][0]
                assert (editor["id"], editor["kind"]) == (EDITOR_SELECTION_ID, "editor")
                assert "fields" not in editor
                properties = (
                    await session.call_tool("get_properties", {"component": component, "variant_id": editor["id"]})
                ).structuredContent
                assert properties is not None
                assert properties["variant"] == editor
                assert properties["editor_panels"]
                assert {"label": "Component name"} in properties["fields"]
                assert all("value" not in field for field in properties["fields"])

                if component == "booster":
                    assert editor["name"] == "Booster Set"
                    assert variants["variants"] == [editor]
                    assert "Separation" in properties["editor_panels"]
                    assert {"label": "Number of Copies"} in properties["fields"]

            first = (await session.call_tool("list_variants", {"component": "body_tube"})).structuredContent
            assert first is not None
            assert first["next_offset"] is not None
            assert first["variants"][0]["name"] == "Custom"
            second = (
                await session.call_tool("list_variants", {"component": "body_tube", "offset": first["next_offset"]})
            ).structuredContent
            assert second is not None
            first_ids = {variant["id"] for variant in first["variants"] if variant["kind"] == "preset"}
            second_ids = {variant["id"] for variant in second["variants"]}
            assert max(first_ids) < min(second_ids)
            assert EDITOR_SELECTION_ID not in second_ids

            preset = first["variants"][1]
            preset_id = preset["id"]
            lookup = (
                await session.call_tool("lookup_presets", {"preset_ids": [preset_id, "preset-9999"]})
            ).structuredContent
            assert lookup is not None
            assert lookup["unknown_ids"] == ["preset-9999"]
            assert lookup["presets"][0]["name"] == preset["name"]

            detail = (
                await session.call_tool("get_properties", {"component": "body_tube", "variant_id": preset_id})
            ).structuredContent
            assert detail is not None
            assert detail["variant"] == preset
            assert "General" in detail["editor_panels"]
            assert "Component name" in detail["editor_fields"]
            values = {field["key"]: field["value"] for field in detail["fields"]}
            assert values["PartNo"] == OPENROCKET_PRESETS[preset_id]["part_number"]

            for tool, arguments in (
                ("list_variants", {"component": "body_tube", "offset": -1}),
                ("lookup_presets", {"preset_ids": [preset_id] * (CATALOG_BATCH_SIZE + 1)}),
                ("get_properties", {"component": "body_tube", "variant_id": "preset-9999"}),
                ("get_properties", {"component": "booster", "variant_id": preset_id}),
                ("get_properties", {"component": "body_tube", "variant_id": preset_id, "path": str(tmp_path)}),
            ):
                assert (await session.call_tool(tool, arguments)).isError

    asyncio.run(read_catalog())
