"""Read the static facts brief checks need from a built OpenRocket design."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from openrocket_env.design.build import BuiltDesign

_AIRFRAME = ("nose_cone", "body_tube", "transition")


@dataclass
class PayloadFit:
    """Describe one payload mass component and the part that holds it."""

    path: str
    mass_kg: float
    packed_diameter_m: float
    packed_length_m: float
    parent_kind: str
    parent_inner_diameter_m: float | None
    parent_length_m: float
    inside_parent: bool


@dataclass
class DesignFacts:
    """Collect sizes and masses that do not need a flight."""

    length_m: float
    max_body_diameter_m: float
    body_tubes: list[tuple[float, float]] = field(default_factory=list)
    payloads: list[PayloadFit] = field(default_factory=list)
    ballast_kg: float = 0.0
    recovery_by_stage: dict[int, int] = field(default_factory=dict)
    stage_count: int = 0

    def record(self) -> dict[str, Any]:
        """Convert the facts to plain JSON data.

        Returns:
            The facts as a dictionary.
        """
        return asdict(self)


def _x(component: Any) -> float:
    """Read a component's absolute position from the rocket tip.

    Args:
        component: Java component.

    Returns:
        The axial position of its first instance, in metres.
    """
    return float(component.getComponentLocations()[0].x)


def _outer_diameter(component: Any, kind: str) -> float:
    """Read the largest outer diameter of an airframe section.

    Args:
        component: Java component.
        kind: nose_cone, body_tube or transition.

    Returns:
        The diameter in metres.
    """
    if kind == "body_tube":
        return 2.0 * float(component.getOuterRadius())
    return 2.0 * max(float(component.getForeRadius()), float(component.getAftRadius()))


def _inner_diameter(component: Any, kind: str) -> float | None:
    """Read the inside diameter available to a payload in a part.

    Args:
        component: Java component.
        kind: The part's component type.

    Returns:
        The diameter in metres, or None when the part is solid or has no inside.
    """
    if kind in ("body_tube", "inner_tube", "tube_coupler"):
        return 2.0 * float(component.getInnerRadius())
    if kind in ("nose_cone", "transition"):
        if bool(component.isFilled()):
            return None
        radius = min(float(component.getForeRadius()), float(component.getAftRadius())) or max(
            float(component.getForeRadius()), float(component.getAftRadius())
        )
        return 2.0 * max(0.0, radius - float(component.getThickness()))
    return None


def inspect_design(built: BuiltDesign, summary_payload_paths: list[str]) -> DesignFacts:
    """Measure a built design's length, diameters, payload fit, ballast, and recovery devices.

    Args:
        built: The built design.
        summary_payload_paths: JSON paths of payload mass components, from the validator.

    Returns:
        The static design facts.
    """
    airframe = [
        (path, c)
        for path, c in built.components.items()
        if built.kinds[path] in _AIRFRAME and _in_main_stack(path, built)
    ]
    fronts = [_x(c) for _, c in airframe]
    backs = [_x(c) + float(c.getLength()) for _, c in airframe]
    facts = DesignFacts(
        length_m=(max(backs) - min(fronts)) if airframe else 0.0,
        max_body_diameter_m=max((_outer_diameter(c, built.kinds[p]) for p, c in airframe), default=0.0),
        stage_count=sum(1 for kind in built.kinds.values() if kind == "stage"),
    )
    facts.body_tubes = [
        (2.0 * float(c.getOuterRadius()), float(c.getLength())) for p, c in airframe if built.kinds[p] == "body_tube"
    ]
    for path in summary_payload_paths:
        component = built.components[path]
        parent_path = path.rsplit(".children[", 1)[0]
        parent = built.components[parent_path]
        parent_kind = built.kinds[parent_path]
        inner = _inner_diameter(parent, parent_kind)
        start, length = _x(component), float(component.getLength())
        parent_start, parent_length = _x(parent), float(parent.getLength())
        packed_diameter = 2.0 * float(component.getRadius())
        inside = (
            inner is not None
            and packed_diameter <= inner + 1e-9
            and start >= parent_start - 1e-9
            and start + length <= parent_start + parent_length + 1e-9
        )
        facts.payloads.append(
            PayloadFit(
                path,
                float(component.getComponentMass()),
                packed_diameter,
                length,
                parent_kind,
                inner,
                parent_length,
                inside,
            )
        )
    for path, component in built.components.items():
        kind = built.kinds[path]
        if kind == "mass_component" and str(component.getMassComponentType().name()) == "MASSCOMPONENT":
            facts.ballast_kg += float(component.getComponentMass()) * len(component.getComponentLocations())
        if kind in ("parachute", "streamer"):
            stage = int(path.split("children[", 2)[1].split("]")[0]) if path.count("children[") >= 1 else 0
            facts.recovery_by_stage[stage] = facts.recovery_by_stage.get(stage, 0) + 1
    return facts


def _in_main_stack(path: str, built: BuiltDesign) -> bool:
    """Check that a component belongs to an axial stage, not a booster or pod.

    Args:
        path: JSON path.
        built: The built design.

    Returns:
        Whether no ancestor is a booster or pod set.
    """
    parts = path.split(".children[")
    for depth in range(1, len(parts)):
        ancestor = ".children[".join(parts[:depth])
        if built.kinds.get(ancestor) in ("booster", "pod_set"):
            return False
    return True
