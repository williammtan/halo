"""Draw a rocket's side view as SVG with OpenRocket's own component shapes.

OpenRocket's RocketFigure panel needs a display, but the shape providers it draws with do not, so this walks the
rocket's active component instances, asks the provider for each one's side-view shapes, and flattens them into SVG
paths. Drawing units are millimetres, with the nose tip at x = 0 and the rocket's axis at y = 0.
"""

import re
from html import escape
from pathlib import Path
from typing import Any

from openrocket_env.constants.viewer import RENDER_MARGIN_MM

try:
    import jpype
except ImportError:  # The worker installs JPype with orhelper; only drawing needs it.
    jpype = None

SHAPE_PROVIDER = "info.openrocket.swing.gui.rocketfigure.RocketComponentShapeProvider"
# Components that draw nothing themselves; their children carry the shapes.
UNDRAWN = frozenset({"Rocket", "AxialStage"})
FLATNESS_M = 0.0002
BODY_KINDS = frozenset({"BodyTube", "NoseCone", "Transition"})


def class_name(component: Any) -> str:
    """Name a component's OpenRocket class without its package.

    Args:
        component: An OpenRocket component.

    Returns:
        The simple class name.
    """
    return str(component.getClass().getSimpleName())


def side_view_paths(helper: Any, ork: Path) -> list[dict[str, Any]]:
    """Load a design file and collect each component's side-view outline.

    Args:
        helper: Interface from an active OpenRocket worker.
        ork: The .ork file.

    Returns:
        One entry per shape: the component's class and name, and its outline as SVG path data in millimetres.
    """
    if jpype is None:
        raise ImportError("Install orhelper (with JPype) to draw rockets.")
    provider = jpype.JClass(SHAPE_PROVIDER)
    segments = jpype.JClass("java.awt.geom.PathIterator")
    rocket = helper.load_doc(str(ork)).getRocket()
    coords = jpype.JArray(jpype.JDouble)(6)  # ty: ignore[not-callable]
    paths: list[dict[str, Any]] = []
    for entry in rocket.getSelectedConfiguration().getActiveInstances().entrySet():
        component = entry.getKey()
        kind = class_name(component)
        if kind in UNDRAWN:
            continue
        for context in entry.getValue():
            for shape in provider.getShapesSide(component, context.transform):
                if not shape.hasShape:
                    continue
                walker = shape.shape.getPathIterator(None, FLATNESS_M)
                parts: list[str] = []
                while not walker.isDone():
                    step = walker.currentSegment(coords)
                    if step == segments.SEG_MOVETO:
                        parts.append(f"M{coords[0] * 1000:.2f} {coords[1] * 1000:.2f}")
                    elif step == segments.SEG_LINETO:
                        parts.append(f"L{coords[0] * 1000:.2f} {coords[1] * 1000:.2f}")
                    elif step == segments.SEG_CLOSE:
                        parts.append("Z")
                    walker.next()
                if parts:
                    paths.append({"kind": kind, "name": str(component.getName()), "d": " ".join(parts)})
    return paths


def _bounds(paths: list[dict[str, Any]]) -> tuple[float, float, float, float]:
    """Find the drawing's extent from its path data.

    Args:
        paths: Outlines from side_view_paths.

    Returns:
        (min x, min y, max x, max y) in millimetres.
    """
    numbers = [float(n) for path in paths for n in re.findall(r"-?\d+(?:\.\d+)?", path["d"])]
    xs, ys = numbers[::2], numbers[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def rocket_svg(paths: list[dict[str, Any]], cg_m: float | None = None, cp_m: float | None = None) -> str:
    """Write the side view as a standalone SVG, with centre of gravity and pressure marks when known.

    Args:
        paths: Outlines from side_view_paths.
        cg_m: Centre of gravity from the nose tip, in metres.
        cp_m: Centre of pressure from the nose tip, in metres.

    Returns:
        The SVG document.
    """
    if not paths:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"></svg>'
    x0, y0, x1, y1 = _bounds(paths)
    radius = max(abs(y0), abs(y1))
    top = -radius - RENDER_MARGIN_MM
    height = 2 * (radius + RENDER_MARGIN_MM)
    left = x0 - RENDER_MARGIN_MM
    width = x1 - x0 + 2 * RENDER_MARGIN_MM
    # Stroke width scales with the rocket so small and large rockets read alike at the same on-screen width.
    stroke = max(width / 1600, 0.05)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{left:.2f} {top:.2f} {width:.2f} {height:.2f}" '
        f'class="rocket" style="--stroke:{stroke:.3f}">'
    ]
    lines.extend(
        f'<path d="{path["d"]}" data-kind="{escape(path["kind"])}"><title>{escape(path["name"])}</title></path>'
        for path in paths
    )
    # Size the marks from the body, not the fins, so they stay inside the tube on every rocket.
    body = [p for p in paths if p["kind"] in BODY_KINDS] or paths
    body_radius = max(abs(v) for v in _bounds(body)[1::2])
    mark = max(body_radius * 0.45, stroke * 5)
    if cg_m is not None:
        x = cg_m * 1000
        lines.append(
            f'<g class="cg"><title>Centre of gravity {cg_m:.3f} m</title>'
            f'<circle cx="{x:.2f}" cy="0" r="{mark:.2f}"/>'
            f'<path d="M{x - mark:.2f} 0 H{x + mark:.2f} M{x:.2f} {-mark:.2f} V{mark:.2f}"/></g>'
        )
    if cp_m is not None:
        x = cp_m * 1000
        lines.append(
            f'<g class="cp"><title>Centre of pressure {cp_m:.3f} m</title>'
            f'<circle cx="{x:.2f}" cy="0" r="{mark:.2f}"/><circle cx="{x:.2f}" cy="0" r="{mark * 0.3:.2f}"/></g>'
        )
    lines.append("</svg>")
    return "\n".join(lines)
