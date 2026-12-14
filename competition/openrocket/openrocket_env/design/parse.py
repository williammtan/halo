"""Validate a design submission without OpenRocket, collecting every problem with its JSON path."""

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from openrocket_env.constants.design import (
    ANGLE_METHODS,
    AXIAL_FROM,
    CLIPPABLE_SHAPES,
    CLUSTER_LAYOUTS,
    CLUSTER_SIZES,
    DEPLOY_EVENTS,
    DIGEST_PREFIX_CHARS,
    ENCLOSED_PARTS,
    IGNITION_EVENTS,
    MAX_COMPONENTS,
    MAX_DEPTH,
    MAX_DESIGN_CHARS,
    MAX_FREEFORM_POINTS,
    MAX_INSTANCES,
    MAX_STAGES,
    MAX_TEXT_CHARS,
    PLUGGED_DELAY,
    RADIAL_FROM,
    SEPARATION_EVENTS,
    SHAPE_PARAMETER_RANGES,
)
from openrocket_env.constants.native_presets import OPENROCKET_PRESETS
from openrocket_env.design.catalog import excluded_presets, matching_curves, material_names
from openrocket_env.design.schema import (
    ALTERNATIVES,
    RELATIVE_ANGLE_ONLY,
    ROW_INSTANCED,
    TOP_LEVEL_KEYS,
    TYPES,
    Field,
)
from openrocket_env.json_input import unique_fields

_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


class SubmissionError(ValueError):
    """Report a submission that is not one readable JSON object."""


@dataclass
class MotorUse:
    """Describe one motor mount's motor and how many copies fly."""

    path: str
    manufacturer: str
    designation: str
    digest: str
    copies: int
    total_impulse_ns: float
    impulse_class: str
    diameter_m: float
    ignition_event: str
    stage_index: int
    in_booster: bool


@dataclass
class DesignSummary:
    """Collect the facts brief checks need that are visible without flying."""

    axial_stages: int = 0
    booster_sets: int = 0
    components: int = 0
    motors: list[MotorUse] = field(default_factory=list)
    recovery_paths: list[str] = field(default_factory=list)
    payload_paths: list[str] = field(default_factory=list)
    declared_target_m: float | None = None
    warnings: list[str] = field(default_factory=list)


def parse_submission(raw: str | bytes) -> dict[str, Any]:
    """Read one submission as a JSON object, rejecting duplicate keys and oversize input.

    Args:
        raw: Submitted text or UTF-8 bytes.

    Returns:
        The parsed object.

    Raises:
        SubmissionError: The text is too large, not UTF-8, not JSON, or not an object.
    """
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    except UnicodeDecodeError as error:
        raise SubmissionError(f"The submission is not UTF-8: {error}") from error
    if len(text) > MAX_DESIGN_CHARS:
        raise SubmissionError(f"The submission is longer than {MAX_DESIGN_CHARS} characters.")
    try:
        design = json.loads(text, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError) as error:
        raise SubmissionError(f"The submission is not valid JSON: {error}") from error
    if not isinstance(design, dict):
        raise SubmissionError("The submission must be one JSON object.")
    return design


def _finite(value: Any) -> bool:
    """Check for a finite number that is not a boolean.

    Args:
        value: Value to check.

    Returns:
        Whether the value is an int or float and finite.
    """
    return type(value) in (int, float) and math.isfinite(value)


class _Validator:
    """Walk a design tree and collect every problem."""

    def __init__(self, permissions: frozenset[str]) -> None:
        """Start an empty walk.

        Args:
            permissions: Gated features the brief allows.
        """
        self.permissions = permissions
        self.issues: list[str] = []
        self.summary = DesignSummary()

    def issue(self, path: str, message: str) -> None:
        """Record one problem.

        Args:
            path: JSON path.
            message: What is wrong.
        """
        self.issues.append(f"{path}: {message}")

    def validate(self, design: dict[str, Any]) -> None:
        """Check the envelope and the whole tree.

        Args:
            design: Parsed submission.
        """
        for key in sorted(set(design) - TOP_LEVEL_KEYS):
            self.issue(key, f"unknown top-level key; allowed: {sorted(TOP_LEVEL_KEYS)}")
        if "declared_target_m" in design:
            value = design["declared_target_m"]
            if not _finite(value) or value <= 0:
                self.issue("declared_target_m", "must be a positive number of metres")
            else:
                self.summary.declared_target_m = float(value)
        rocket = design.get("rocket")
        if not isinstance(rocket, dict) or rocket.get("type") != "rocket":
            self.issue("rocket", 'must be a node with "type": "rocket"')
            return
        self.node(rocket, "rocket", depth=0, stage_index=-1, copies=1, in_booster=False)
        if self.summary.components > MAX_COMPONENTS:
            self.issue("rocket", f"has {self.summary.components} components; the limit is {MAX_COMPONENTS}")
        stages = [c for c in rocket.get("children", []) if isinstance(c, dict)]
        if not stages:
            self.issue("rocket.children", "needs at least one stage")
        if len(stages) > MAX_STAGES:
            self.issue("rocket.children", f"has {len(stages)} stages; the limit is {MAX_STAGES}")

    def node(self, node: Any, path: str, *, depth: int, stage_index: int, copies: int, in_booster: bool) -> None:
        """Check one node and its children.

        Args:
            node: JSON node.
            path: JSON path.
            depth: Nesting depth (the rocket is 0).
            stage_index: Index of the axial stage that holds the node.
            copies: How many copies of the node fly, from instanced ancestors.
            in_booster: Whether the node is inside a booster.
        """
        if not isinstance(node, dict):
            self.issue(path, "must be an object")
            return
        kind = node.get("type")
        if kind not in TYPES:
            self.issue(path, f"unknown type {kind!r}")
            return
        self.summary.components += 1
        if depth > MAX_DEPTH:
            self.issue(path, f"is nested deeper than {MAX_DEPTH} levels")
        spec = TYPES[kind]
        allowed = set(spec.fields) | set(spec.blocks) | {"type"} | ({"children"} if spec.children else set())
        for key in sorted(set(node) - allowed):
            self.issue(f"{path}.{key}", f"is not a field of {kind}")
        if kind == "stage":
            self.summary.axial_stages += 1
        if kind == "booster":
            self.summary.booster_sets += 1
        if kind in ("parachute", "streamer"):
            self.summary.recovery_paths.append(path)
        if kind == "mass_component" and node.get("mass_type") == "payload":
            self.summary.payload_paths.append(path)
        self.fields(node, kind, path)
        self.rules(node, kind, path)
        own_copies = copies
        if "instances" in node and kind in ("booster", "pod_set"):
            count = node["instances"].get("count") if isinstance(node["instances"], dict) else None
            own_copies = copies * (count if isinstance(count, int) and count > 0 else 1)
        self.blocks(node, kind, path, stage_index, own_copies, in_booster or kind == "booster")
        children = node.get("children", [])
        if not isinstance(children, list):
            self.issue(f"{path}.children", "must be a list")
            return
        for index, child in enumerate(children):
            child_path = f"{path}.children[{index}]"
            if isinstance(child, dict) and child.get("type") in TYPES and child["type"] not in spec.children:
                self.issue(child_path, f"{child['type']} cannot go inside {kind}; allowed: {list(spec.children)}")
                continue
            child_stage = index if kind == "rocket" else stage_index
            self.node(
                child,
                child_path,
                depth=depth + 1,
                stage_index=child_stage,
                copies=own_copies,
                in_booster=in_booster or kind == "booster",
            )
        if kind in ("stage", "booster", "pod_set") and not children:
            self.issue(f"{path}.children", "needs at least one nose cone, body tube or transition")

    def fields(self, node: dict[str, Any], kind: str, path: str) -> None:
        """Check every scalar field of a node.

        Args:
            node: JSON node.
            kind: Component type.
            path: JSON path.
        """
        spec = TYPES[kind]
        for name, field_spec in spec.fields.items():
            if name in node:
                self.value(node[name], field_spec, f"{path}.{name}")
        for group in ALTERNATIVES:
            present = [name for name in group if name in node]
            if len(present) > 1:
                self.issue(path, f"set only one of {list(group)}")

    def value(self, value: Any, spec: Field, path: str) -> None:
        """Check one scalar value against its field's kind, range, list and permission.

        Args:
            value: JSON value.
            spec: Registry entry.
            path: JSON path.
        """
        if value == "auto":
            if not spec.auto:
                self.issue(path, 'does not accept "auto"')
            return
        if spec.gated and spec.gated not in self.permissions:
            self.issue(path, f"needs the brief's {spec.gated!r} permission")
            return
        kind = spec.kind
        if kind in ("len", "dia", "ang", "num"):
            if not _finite(value):
                self.issue(path, "must be a finite number")
                return
            self.bounds(float(value), spec, path)
        elif kind == "int":
            if type(value) is not int:
                self.issue(path, "must be an integer")
                return
            self.bounds(float(value), spec, path)
        elif kind == "bool":
            if type(value) is not bool:
                self.issue(path, "must be true or false")
        elif kind == "str":
            if not isinstance(value, str) or len(value) > MAX_TEXT_CHARS:
                self.issue(path, f"must be text of at most {MAX_TEXT_CHARS} characters")
        elif kind == "enum":
            if value not in spec.choices:
                self.issue(path, f"must be one of {list(spec.choices)}")
        elif kind.startswith("mat_"):
            self.material(kind[4:], value, path)

    def bounds(self, number: float, spec: Field, path: str) -> None:
        """Check a number against its field's range.

        Args:
            number: Value to check.
            spec: Registry entry.
            path: JSON path.
        """
        if spec.low is not None and (number < spec.low if spec.low_inclusive else number <= spec.low):
            self.issue(path, f"must be {'at least' if spec.low_inclusive else 'above'} {spec.low:g}")
        if spec.high is not None and number > spec.high:
            self.issue(path, f"must be at most {spec.high:g}")

    def material(self, kind: str, value: Any, path: str) -> None:
        """Check a material name, or a custom material the brief allows.

        Args:
            kind: "bulk", "surface" or "line".
            value: JSON value.
            path: JSON path.
        """
        if isinstance(value, dict):
            if "custom_materials" not in self.permissions:
                self.issue(path, "custom materials need the brief's 'custom_materials' permission")
            elif (
                set(value) != {"name", "density"}
                or not isinstance(value["name"], str)
                or not _finite(value["density"])
                or value["density"] <= 0
            ):
                self.issue(path, "a custom material is {name, density} with a positive density")
            return
        if value not in material_names(kind):
            self.issue(path, f"unknown {kind} material {value!r}; see the material list")

    def rules(self, node: dict[str, Any], kind: str, path: str) -> None:
        """Check rules that tie fields of one node together.

        Args:
            node: JSON node.
            kind: Component type.
            path: JSON path.
        """
        shape = node.get("shape")
        if "shape_parameter" in node and _finite(node["shape_parameter"]):
            limits = SHAPE_PARAMETER_RANGES.get(shape) if isinstance(shape, str) else None
            if limits is None:
                usable = [name for name, rng in SHAPE_PARAMETER_RANGES.items() if rng]
                self.issue(f"{path}.shape_parameter", f"needs shape set to one of {usable}")
            elif not limits[0] <= node["shape_parameter"] <= limits[1]:
                self.issue(f"{path}.shape_parameter", f"{shape} accepts {limits[0]:g} to {limits[1]:.4g}")
        if node.get("clipped") is True and shape not in CLIPPABLE_SHAPES:
            self.issue(f"{path}.clipped", f"only shapes {list(CLIPPABLE_SHAPES)} can be clipped")
        tab_fields = [name for name in ("tab_length_m", "tab_offset_m", "tab_offset_from") if name in node]
        height = node.get("tab_height_m", 0)
        if tab_fields and not (_finite(height) and height > 0):
            self.issue(path, f"{tab_fields} need tab_height_m above 0")
        if "custom_reference_length_m" in node and node.get("reference_type") != "custom":
            self.issue(f"{path}.custom_reference_length_m", 'is only used when reference_type is "custom"')
        heights = ("total_height_m", "base_height_m", "flange_height_m")
        if (
            kind == "rail_button"
            and all(_finite(node.get(k)) for k in heights)
            and node["total_height_m"] < node["base_height_m"] + node["flange_height_m"]
        ):
            self.issue(f"{path}.total_height_m", "must be at least base_height_m plus flange_height_m")

    def blocks(
        self, node: dict[str, Any], kind: str, path: str, stage_index: int, copies: int, in_booster: bool
    ) -> None:
        """Check the structured blocks of a node.

        Args:
            node: JSON node.
            kind: Component type.
            path: JSON path.
            stage_index: Axial stage holding the node.
            copies: Copies of this node that fly.
            in_booster: Whether the node is in or is a booster.
        """
        checks = {
            "position": lambda b, p: self.position(b, p, kind, node),
            "radial": self.radial,
            "angle": lambda b, p: self.angle(b, p, kind),
            "instances": lambda b, p: self.instances(b, p, kind),
            "preset": lambda b, p: self.preset(b, p, kind),
            "appearance": self.appearance,
            "overrides": self.overrides,
            "cluster": self.cluster,
            "points": self.points,
            "deploy": self.deploy,
            "separation": self.separation,
            "active": lambda b, p: None if type(b) is bool else self.issue(p, "must be true or false"),
        }
        for name, check in checks.items():
            if name in node:
                check(node[name], f"{path}.{name}")
        if "motor_mount" in node:
            layout = node.get("cluster", "single")
            cluster = CLUSTER_SIZES.get(layout, 1) if kind == "inner_tube" else 1
            self.motor_mount(node["motor_mount"], f"{path}.motor_mount", stage_index, copies * cluster, in_booster)

    def _object(self, block: Any, path: str, allowed: set[str]) -> bool:
        """Check that a block is an object with only known keys.

        Args:
            block: JSON value.
            path: JSON path.
            allowed: Allowed keys.

        Returns:
            Whether the block is an object.
        """
        if not isinstance(block, dict):
            self.issue(path, "must be an object")
            return False
        for key in sorted(set(block) - allowed):
            self.issue(f"{path}.{key}", f"unknown key; allowed: {sorted(allowed)}")
        return True

    def _number(
        self, block: dict[str, Any], key: str, path: str, *, low: float | None = None, required: bool = False
    ) -> None:
        """Check an optional or required number inside a block.

        Args:
            block: The block.
            key: Key to check.
            path: JSON path of the block.
            low: Lowest allowed value, inclusive.
            required: Whether the key must be present.
        """
        if key not in block:
            if required:
                self.issue(f"{path}.{key}", "required")
            return
        value = block[key]
        if not _finite(value):
            self.issue(f"{path}.{key}", "must be a finite number")
        elif low is not None and value < low:
            self.issue(f"{path}.{key}", f"must be at least {low:g}")

    def position(self, block: Any, path: str, kind: str, node: dict[str, Any]) -> None:
        """Check a position block, and whether an enclosed part starts outside its parent.

        OpenRocket moves a part aft for a positive offset whatever it is measured from, so a part placed with a
        positive offset from the bottom (or a negative one from the top) sticks out of its parent. That is fatal
        for a payload (no longer enclosed) and for a part with an automatic packed diameter (it collapses and
        OpenRocket rescales its length); for other parts, such as ballast, it is only warned about, since
        OpenRocket simply counts their mass where they are.

        Args:
            block: JSON value.
            path: JSON path.
            kind: Component type.
            node: The node holding the block.
        """
        if not self._object(block, path, {"from", "offset_m"}):
            return
        if block.get("from") not in AXIAL_FROM:
            self.issue(f"{path}.from", f"must be one of {list(AXIAL_FROM)}")
        self._number(block, "offset_m", path)
        offset = block.get("offset_m", 0.0)
        if kind not in ENCLOSED_PARTS or not _finite(offset):
            return
        if not {"bottom": offset > 0, "top": offset < 0}.get(block.get("from"), False):
            return
        explained = (
            f"puts this part outside its parent: a positive offset moves a part aft (toward the tail) whatever it "
            f"is measured from, so from {block['from']} it must be {'0 or negative' if block['from'] == 'bottom' else '0 or positive'}"
        )
        if node.get("mass_type") == "payload":
            self.issue(f"{path}.offset_m", f"{explained}; a payload must be enclosed")
        elif node.get("packed_diameter_m") == "auto":
            self.issue(f"{path}.offset_m", f"{explained}; outside its parent an automatic packed diameter collapses")
        else:
            self.summary.warnings.append(f"{path}.offset_m: {explained}")

    def radial(self, block: Any, path: str) -> None:
        """Check a radial block.

        Args:
            block: JSON value.
            path: JSON path.
        """
        if self._object(block, path, {"from", "offset_m"}):
            if block.get("from") not in RADIAL_FROM:
                self.issue(f"{path}.from", f"must be one of {list(RADIAL_FROM)}")
            self._number(block, "offset_m", path, low=0.0)

    def angle(self, block: Any, path: str, kind: str) -> None:
        """Check an angle block.

        Args:
            block: JSON value.
            path: JSON path.
            kind: Component type.
        """
        if self._object(block, path, {"method", "offset_deg"}):
            method = block.get("method", "relative")
            if method not in ANGLE_METHODS:
                self.issue(f"{path}.method", f"must be one of {list(ANGLE_METHODS)}")
            elif kind in RELATIVE_ANGLE_ONLY and method != "relative":
                self.issue(f"{path}.method", f'{kind} only supports "relative"')
            self._number(block, "offset_deg", path)

    def instances(self, block: Any, path: str, kind: str) -> None:
        """Check an instances block.

        Args:
            block: JSON value.
            path: JSON path.
            kind: Component type.
        """
        allowed = {"count", "separation_m"} if kind in ROW_INSTANCED else {"count"}
        if self._object(block, path, allowed):
            count = block.get("count")
            if type(count) is not int or not 1 <= count <= MAX_INSTANCES:
                self.issue(f"{path}.count", f"must be an integer from 1 to {MAX_INSTANCES}")
            self._number(block, "separation_m", path, low=0.0)

    def preset(self, block: Any, path: str, kind: str) -> None:
        """Check a preset ID against the Parts Library and the component type.

        Args:
            block: JSON value.
            path: JSON path.
            kind: Component type.
        """
        entry = OPENROCKET_PRESETS.get(block) if isinstance(block, str) else None
        if entry is None:
            self.issue(path, "unknown Parts Library preset ID")
        elif entry["type"] != TYPES[kind].preset_type:
            self.issue(path, f"is a {entry['type']} preset; {kind} takes {TYPES[kind].preset_type} presets")
        elif block in excluded_presets().get(kind, {}):
            self.issue(path, "this Parts Library preset has inconsistent sizes in OpenRocket and is not offered")

    def appearance(self, block: Any, path: str) -> None:
        """Check an appearance block.

        Args:
            block: JSON value.
            path: JSON path.
        """
        if self._object(block, path, {"color"}) and not (
            isinstance(block.get("color"), str) and _COLOR.match(block["color"])
        ):
            self.issue(f"{path}.color", 'must look like "#rrggbb"')

    def overrides(self, block: Any, path: str) -> None:
        """Check an overrides block and its permission.

        Args:
            block: JSON value.
            path: JSON path.
        """
        if "overrides" not in self.permissions:
            self.issue(path, "needs the brief's 'overrides' permission")
            return
        keys = {"mass_kg", "cg_m", "cd", "children_mass", "children_cg", "children_cd"}
        if self._object(block, path, keys):
            self._number(block, "mass_kg", path, low=0.0)
            self._number(block, "cg_m", path)
            self._number(block, "cd", path, low=0.0)
            for key in ("children_mass", "children_cg", "children_cd"):
                if key in block and type(block[key]) is not bool:
                    self.issue(f"{path}.{key}", "must be true or false")

    def cluster(self, block: Any, path: str) -> None:
        """Check a cluster layout name.

        Args:
            block: JSON value.
            path: JSON path.
        """
        if block not in CLUSTER_LAYOUTS:
            self.issue(path, f"must be one of {list(CLUSTER_LAYOUTS)}")

    def points(self, block: Any, path: str) -> None:
        """Check a freeform fin outline.

        Args:
            block: JSON value.
            path: JSON path.
        """
        if (
            not isinstance(block, list)
            or not 3 <= len(block) <= MAX_FREEFORM_POINTS
            or any(not isinstance(p, list) or len(p) != 2 or not all(_finite(v) for v in p) for p in block)
        ):
            self.issue(path, f"must be 3 to {MAX_FREEFORM_POINTS} [x, y] pairs of numbers")
            return
        if block[0] != [0, 0] and block[0] != [0.0, 0.0]:
            self.issue(path, "must start at [0, 0]")
        if block[-1][1] != 0 or block[-1][0] <= 0:
            self.issue(path, "must end on the root (y = 0) aft of the start")
        if any(y < 0 for _, y in block):
            self.issue(path, "y values must not be negative")

    def _event(self, block: Any, path: str, events: tuple[str, ...], altitude_events: set[str]) -> None:
        """Check a deploy or separation block.

        Args:
            block: JSON value.
            path: JSON path.
            events: Allowed events.
            altitude_events: Events that need altitude_m.
        """
        if self._object(block, path, {"event", "altitude_m", "delay_s"}):
            event = block.get("event")
            if event not in events:
                self.issue(f"{path}.event", f"must be one of {list(events)}")
            self._number(block, "altitude_m", path, low=0.0, required=event in altitude_events)
            self._number(block, "delay_s", path, low=0.0)

    def deploy(self, block: Any, path: str) -> None:
        """Check a deploy block.

        Args:
            block: JSON value.
            path: JSON path.
        """
        self._event(block, path, DEPLOY_EVENTS, {"altitude"})

    def separation(self, block: Any, path: str) -> None:
        """Check a separation block.

        Args:
            block: JSON value.
            path: JSON path.
        """
        self._event(block, path, SEPARATION_EVENTS, {"altitude_ascending", "altitude_descending"})

    def motor_mount(self, block: Any, path: str, stage_index: int, copies: int, in_booster: bool) -> None:
        """Check a motor_mount block against OpenRocket's motor list.

        Args:
            block: JSON value.
            path: JSON path.
            stage_index: Axial stage holding the mount.
            copies: Copies of the mount that fly, including the cluster.
            in_booster: Whether the mount is in a booster.
        """
        if not self._object(block, path, {"overhang_m", "motor", "ejection_delay_s", "ignition"}):
            return
        self._number(block, "overhang_m", path)
        ignition_event = "automatic"
        if "ignition" in block and self._object(block["ignition"], f"{path}.ignition", {"event", "delay_s"}):
            ignition_event = block["ignition"].get("event", "automatic")
            if ignition_event not in IGNITION_EVENTS:
                self.issue(f"{path}.ignition.event", f"must be one of {list(IGNITION_EVENTS)}")
            self._number(block["ignition"], "delay_s", f"{path}.ignition", low=0.0)
        motor = block.get("motor")
        if motor is None:
            return
        if not self._object(motor, f"{path}.motor", {"manufacturer", "designation", "digest"}):
            return
        if not isinstance(motor.get("manufacturer"), str) or not isinstance(motor.get("designation"), str):
            self.issue(f"{path}.motor", "needs manufacturer and designation as OpenRocket names them")
            return
        curves = matching_curves(motor["manufacturer"], motor["designation"])
        if not curves:
            self.issue(
                f"{path}.motor", f"no motor {motor['manufacturer']} {motor['designation']} in OpenRocket's database"
            )
            return
        if "digest" in motor:
            digest = motor["digest"]
            if not isinstance(digest, str) or len(digest) < DIGEST_PREFIX_CHARS:
                self.issue(f"{path}.motor.digest", f"give at least the first {DIGEST_PREFIX_CHARS} characters")
                return
            # A prefix names the curve, as search_motors shows it; the same file may be listed twice.
            curves = [pair for pair in curves if pair[1]["digest"].startswith(digest.lower())]
            if not curves:
                self.issue(f"{path}.motor.digest", "does not match any thrust curve of this motor")
                return
        elif len({curve["digest"] for _, curve in curves}) > 1:
            digests = sorted({curve["digest"][:DIGEST_PREFIX_CHARS] for _, curve in curves})
            self.issue(f"{path}.motor.digest", f"required: this motor has {len(digests)} thrust curves {digests}")
            return
        motor_set, curve = curves[0]
        delay = block.get("ejection_delay_s", PLUGGED_DELAY)
        if delay == PLUGGED_DELAY:
            if PLUGGED_DELAY not in curve["delays"]:
                self.issue(
                    f"{path}.ejection_delay_s", f"this thrust curve is not sold plugged; delays {curve['delays']}"
                )
        elif not _finite(delay) or delay < 0:
            self.issue(f"{path}.ejection_delay_s", 'must be a delay in seconds or "plugged"')
        elif delay not in curve["delays"] and "custom_delays" not in self.permissions:
            self.issue(f"{path}.ejection_delay_s", f"this thrust curve is sold with delays {curve['delays']}")
        self.summary.motors.append(
            MotorUse(
                path=path,
                manufacturer=motor["manufacturer"],
                designation=motor_set["designation"],
                digest=curve["digest"],
                copies=copies,
                total_impulse_ns=float(curve["total_impulse_ns"] or 0.0),
                impulse_class=motor_set["impulse_class"],
                diameter_m=float(motor_set["diameter_m"]),
                ignition_event=ignition_event,
                stage_index=stage_index,
                in_booster=in_booster,
            )
        )


def validate_design(
    design: dict[str, Any], permissions: frozenset[str] = frozenset()
) -> tuple[list[str], DesignSummary]:
    """Check a parsed submission against the design format.

    Args:
        design: Parsed submission object.
        permissions: Gated features the brief allows.

    Returns:
        Every problem found, each starting with its JSON path, and a summary for brief checks.
    """
    validator = _Validator(permissions)
    validator.validate(design)
    return validator.issues, validator.summary
