"""Check the read-only design catalog: complete against the registry, and every tool answers."""

import json
import re
from pathlib import Path

import pytest

from openrocket_env.briefs.load import get_brief
from openrocket_env.briefs.render import EXAMPLE_DESIGN, render_prompt
from openrocket_env.constants.briefs import EXTRA_BRIEF_DIRS_ENV
from openrocket_env.constants.design import DIGEST_PREFIX_CHARS
from openrocket_env.design.catalog import component_fields, motors
from openrocket_env.design.schema import BLOCK_DOCS, TYPES
from openrocket_env.mcp import design_server, design_tools

SPEC = Path(__file__).resolve().parents[2] / "docs" / "DESIGN_JSON_PROPOSAL.md"


def test_catalog_describes_exactly_the_registry() -> None:
    """Serve every registry type, field, and block, and nothing else."""
    exported = component_fields()["components"]
    assert set(exported) == set(TYPES)
    for kind, spec in TYPES.items():
        described = design_tools.describe_component(kind)
        assert set(described["fields"]) == set(spec.fields), kind
        assert set(described["blocks"]) == set(spec.blocks), kind
        assert described["children"] == list(spec.children)
        for name, field in spec.fields.items():
            entry = described["fields"][name]
            assert entry["kind"] == field.kind
            assert entry.get("accepts_auto", False) == bool(field.auto)
            assert entry.get("needs_permission") == field.gated
            if field.choices:
                assert [c["value"] for c in entry["choices"]] == list(field.choices)
            # The export must match the registry; re-run export_design_catalog after changing either.
            assert entry["doc"] == field.doc
            assert entry.get("minimum") == field.low
            assert entry.get("maximum") == field.high
            assert entry.get("minimum_inclusive", True) == (field.low_inclusive if field.low is not None else True)
    assert set(BLOCK_DOCS) >= {block for spec in TYPES.values() for block in spec.blocks}


def _rows(page: dict) -> list[dict]:
    """Turn a columns-and-rows page back into row objects.

    Args:
        page: A table page from a catalog tool.

    Returns:
        One dict per row.
    """
    return [dict(zip(page["columns"], row, strict=True)) for row in page["rows"]]


def test_motor_search_and_lookup() -> None:
    """Find 29 mm F motors, sorted by impulse, and read one motor's curves with delays."""
    page = design_tools.search_motors(impulse_class="F", diameter_mm=29)
    rows = _rows(page)
    assert page["total"] > len(rows) > 0
    assert all(m["class"] == "F" and len(m["digest"]) == DIGEST_PREFIX_CHARS for m in rows)
    impulses = [m["total_impulse_ns"] for m in rows]
    assert impulses == sorted(impulses)
    c6 = design_tools.get_motor("Estes", "C6")["motors"][0]
    digests = {curve[c6["curve_columns"].index("digest")] for curve in c6["curves"]}
    assert digests == {"c8743ef3", "743fbf9a"}
    assert len(motors()["motors"]) == 1088


def test_motor_filters_and_duplicates() -> None:
    """Filter by thrust and length, and list a thrust curve once even when its motor set repeats it."""
    rows = _rows(design_tools.search_motors(impulse_class="G", min_average_thrust_n=100, max_length_mm=150))
    assert rows
    assert all(m["average_thrust_n"] >= 100 and m["length_mm"] <= 150.5 for m in rows)
    f12 = _rows(design_tools.search_motors(manufacturer="AeroTech", query="F12J"))
    assert len(f12) == len({m["digest"] for m in f12}) == 1


def test_motor_lookup_accepts_everyday_names() -> None:
    """Find the AeroTech F42T/L as "F42T", "f42" or its full designation."""
    for name in ("F42T", "f42", "F42T/L"):
        assert design_tools.get_motor("aerotech", name)["motors"][0]["designation"] == "F42T/L"


def test_digest_prefixes_are_unique() -> None:
    """Keep the shown digest prefix unique across every thrust curve, so a prefix names one curve."""
    digests = {curve["digest"] for motor_set in motors()["motors"] for curve in motor_set["curves"]}
    assert len({d[:DIGEST_PREFIX_CHARS] for d in digests}) == len(digests)


def test_presets_and_materials_are_searchable() -> None:
    """Search presets by size and materials by name, and serve paste-ready nodes."""
    tubes = design_tools.search_presets("body_tube", min_diameter_m=0.065, max_diameter_m=0.067)
    assert tubes["total"] > 0
    node = design_tools.get_preset("launch_lug", "preset-2519")["node"]
    assert node["type"] == "launch_lug"
    assert node["preset"] == "preset-2519"
    assert any(row["name"] == "Balsa" for row in _rows(design_tools.list_materials("bulk", query="balsa")))
    assert all(row["preset"].startswith("preset-") for row in _rows(tubes))
    with pytest.raises(ValueError, match="Unknown component"):
        design_tools.describe_component("warp_drive")


def test_validate_design_uses_the_brief_without_flying() -> None:
    """Report format errors and static brief checks for the spec's example."""
    text = SPEC.read_text()
    section = text[text.index("## 11. Examples") : text.index("# Part 2.")]
    example = json.loads(re.findall(r"```json\n(.*?)```", section, re.DOTALL)[0])
    result = design_tools.validate_design(example, "battle-of-the-rockets-target-altitude")
    assert result["status"] in ("valid", "illegal")
    assert result["issues"] == []
    broken = design_tools.validate_design({"rocket": {"type": "rocket", "children": []}}, "arc-2027")
    assert broken["status"] == "invalid_design"
    as_text = design_tools.validate_design(json.dumps(example), "battle-of-the-rockets-target-altitude")
    assert as_text == result
    assert design_tools.submit_design(example, "battle-of-the-rockets-target-altitude") == {"submitted": True, **result}
    with pytest.raises(ValueError, match="Not submitted: design is not valid JSON"):
        design_tools.submit_design(json.dumps(example)[:-1], "battle-of-the-rockets-target-altitude")
    assert design_tools.unparseable_design("[1, 2]") == "design must be a JSON object."


def test_a_block_name_is_explained_as_a_block() -> None:
    """Explain that motor_mount is a block, not a component type, when a model asks for it."""
    with pytest.raises(ValueError, match="block inside a component"):
        design_tools.describe_component("motor_mount")
    with pytest.raises(ValueError, match="Use list_components"):
        design_tools.describe_component("warp_drive")


def test_rules_summary_lists_nesting_and_caps() -> None:
    """Summarise nesting for every container type and the size caps."""
    rules = design_tools.get_rules()
    assert set(rules["nesting"]) == {k for k, spec in TYPES.items() if spec.children}
    assert rules["caps"]["max_components"] > 0


def test_submit_design_saves_when_a_folder_is_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Save an accepted submission for a harness to grade, named by brief."""
    monkeypatch.setenv("OPENROCKET_SUBMISSION_DIR", str(tmp_path))
    design_tools.submit_design({"rocket": {"type": "rocket", "children": []}}, "arc-2027")
    (saved,) = tmp_path.glob("arc-2027-*.json")
    assert json.loads(saved.read_text()) == {"rocket": {"type": "rocket", "children": []}}


def test_read_brief_gives_the_dataset_prompt() -> None:
    """Serve a harness the same prompt Halo's dataset gives the model."""
    assert design_tools.read_brief("arc-2027")["prompt"] == render_prompt(get_brief("arc-2027"))


def test_broken_json_is_located_and_counted() -> None:
    """Point at where a design's JSON breaks and report unbalanced brackets."""
    text = json.dumps({"rocket": {"type": "rocket", "children": [{"type": "stage", "children": []}]}})
    problem = design_tools.unparseable_design(text[:-1] + "]}")
    assert problem is not None
    assert "<<HERE>>" in problem
    assert "']'" in problem
    assert design_tools.validate_design(text[:-1], "arc-2027")["status"] == "unparseable"


def test_motor_names_with_a_delay_are_found() -> None:
    """Find the AeroTech F42T/L from the rule-book name F42-4T."""
    assert design_tools.get_motor("AeroTech", "F42-4T")["motors"][0]["designation"] == "F42T/L"


def test_numbers_sent_as_text_are_converted() -> None:
    """Accept "15" where a tool expects a number, and refuse text that is not one."""
    assert design_server._numeric("search_motors", {"offset": "15", "diameter_mm": "29"}) == {
        "offset": 15,
        "diameter_mm": 29.0,
    }
    with pytest.raises(ValueError, match="must be a number"):
        design_server._numeric("search_motors", {"offset": "many"})


def _with_chute_position(offset_m: float, packed_diameter: object, payload: bool = False) -> dict:
    """Build the spec's example with one recovery part moved, for the placement rules.

    Args:
        offset_m: Offset from the bottom of the airframe.
        packed_diameter: The part's packed diameter.
        payload: Whether to move a payload instead of the parachute.

    Returns:
        The submission.
    """
    text = SPEC.read_text()
    section = text[text.index("## 11. Examples") : text.index("# Part 2.")]
    design = json.loads(re.findall(r"```json\n(.*?)```", section, re.DOTALL)[0])
    tube = next(c for c in design["rocket"]["children"][0]["children"] if c["type"] == "body_tube")
    part = {
        "type": "mass_component",
        "name": "Moved",
        "mass_kg": 0.01,
        "packed_length_m": 0.02,
        "packed_diameter_m": packed_diameter,
        "position": {"from": "bottom", "offset_m": offset_m},
    }
    if payload:
        part["mass_type"] = "payload"
    tube.setdefault("children", []).append(part)
    return design


def test_parts_outside_their_parent_are_refused_or_warned() -> None:
    """Refuse a payload or auto-sized part placed past its parent's end, and only warn for other parts."""
    brief = "battle-of-the-rockets-target-altitude"
    payload = design_tools.validate_design(_with_chute_position(0.1, 0.02, payload=True), brief)
    assert payload["status"] == "invalid_design"
    assert "a payload must be enclosed" in payload["issues"][0]
    auto = design_tools.validate_design(_with_chute_position(0.1, "auto"), brief)
    assert "automatic packed diameter collapses" in auto["issues"][0]
    ballast = design_tools.validate_design(_with_chute_position(0.1, 0.02), brief)
    assert ballast["status"] != "invalid_design"
    assert "moves a part aft" in ballast["warnings"][0]
    inside = design_tools.validate_design(_with_chute_position(-0.1, "auto"), brief)
    assert "warnings" not in inside
    assert not inside["issues"]


def test_a_declared_target_on_a_point_brief_is_reported_before_grading() -> None:
    """Report declared_target_m on a brief that does not take one, as the grader does."""
    design = _with_chute_position(-0.1, 0.02)
    design["declared_target_m"] = 335.0
    result = design_tools.validate_design(design, "battle-of-the-rockets-target-altitude")
    assert any(c["check_id"] == "declared_target" and not c["passed"] for c in result["checks"])


def test_tools_serve_a_brief_from_an_extra_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer validate_design for a brief outside tier 1 exactly as for the same brief inside it."""
    brief = {**get_brief("arc-2027"), "brief_id": "gen-test-0001", "tier": 3}
    (tmp_path / "gen-test-0001.json").write_text(json.dumps(brief), encoding="utf-8")
    monkeypatch.setenv(EXTRA_BRIEF_DIRS_ENV, str(tmp_path))
    design = json.loads(EXAMPLE_DESIGN)
    generated = json.dumps(design_tools.validate_design(design, "gen-test-0001"))
    assert generated.replace("gen-test-0001", "arc-2027") == json.dumps(
        design_tools.validate_design(design, "arc-2027")
    )
    assert design_tools.read_brief("gen-test-0001")["prompt"] == render_prompt(brief)
