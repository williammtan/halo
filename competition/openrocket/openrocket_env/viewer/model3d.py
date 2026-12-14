"""Build a 3D model of a rocket design as a glTF binary (.glb) with the Sculta CAD tool.

OpenRocket's own 3D view needs OpenGL, so this reads each active component instance's geometry from the design and
writes Sculta parts for each instance: one for the component, plus extra parts for shoulders and loaded motors. Then
`sculta-3d` (run through npx at a pinned version) meshes the parts and exports them. The Sculta frame is Z-up in
millimetres, with the nose tip at the origin and the tail toward -Z:
Sculta (X, Y, Z) is OpenRocket (y, -z, -x), a turn of the axes, so the model is not mirrored. The glTF file is Y-up
in metres, so the rocket stands upright.

Part names start with their role. The viewer makes the `shell_` parts see-through to show the inside parts.
"""

import contextlib
import json
import math
import os
import shutil
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from openrocket_env.constants.model3d import (
    CUT_OVERRUN_MM,
    MASS_KINDS,
    MIN_SIZE_MM,
    MM_PER_M,
    MODEL_BUTTON_SEGMENTS,
    MODEL_COLORS,
    MODEL_REVOLVE_SAMPLES,
    MODEL_SEGMENTS,
    SCULTA_FIRST_TIMEOUT_S,
    SCULTA_PACKAGE,
    SCULTA_STOP_TIMEOUT_S,
    SCULTA_TIMEOUT_S,
    SHELL_KINDS,
    TUBE_KINDS,
    UNDRAWN_KINDS,
)
from openrocket_env.viewer.render import class_name

try:
    import jpype
except ImportError:  # The worker installs JPype with orhelper; only model building needs it.
    jpype = None

# Windows has no process groups or SIGKILL, so Sculta is stopped another way there.
_WINDOWS = os.name == "nt"


def _placement(transform: Any, zero: Any, unit_y: Any) -> dict[str, Any]:
    """Place a part by its instance transform in the Sculta frame.

    The turn comes from the transform's rotation, not from the origin's position, so a part on a pod or a side
    booster keeps the angle of its own instance.

    Args:
        transform: The instance's OpenRocket transformation, in metres.
        zero: OpenRocket's zero coordinate.
        unit_y: OpenRocket's unit +y coordinate.

    Returns:
        The origin in Sculta millimetres and the part's turn about the rocket axis in degrees.
    """
    origin = transform.transform(zero)
    tip = transform.transform(unit_y)
    at = (origin.y * MM_PER_M, -origin.z * MM_PER_M, -origin.x * MM_PER_M)
    return {"at": at, "turn": math.degrees(math.atan2(-(tip.z - origin.z), tip.y - origin.y))}


def _profile(component: Any, radius: Any) -> list[tuple[float, float]]:
    """Sample a symmetric component's radius along its length.

    Args:
        component: A nose cone, transition or body tube.
        radius: The component's method that gives a radius at an axial position.

    Returns:
        (radius, z) points in Sculta millimetres, from the fore end to the aft end.
    """
    length = component.getLength()
    samples = 1 if class_name(component) == "BodyTube" else MODEL_REVOLVE_SAMPLES
    points = []
    for step in range(samples + 1):
        x = length * step / samples
        points.append((max(float(radius(x)), 0.0) * MM_PER_M, -x * MM_PER_M))
    return points


def _shell_parts(component: Any) -> list[dict[str, Any]]:
    """Describe a nose cone, transition or body tube and its shoulders.

    Args:
        component: A symmetric OpenRocket component.

    Returns:
        A revolved part for the body, and a tube part for each shoulder, in the component's local frame.
    """
    outer = _profile(component, component.getRadius)
    inner = None if component.isFilled() else _profile(component, component.getInnerRadius)
    parts: list[dict[str, Any]] = [{"shape": "revolve", "outer": outer, "inner": inner, "offset": 0.0}]
    kind = class_name(component)
    if kind == "BodyTube":
        return parts
    # Shoulders fit inside the neighbouring body tubes, so they stay inside parts.
    aft = component.getAftShoulderLength()
    if aft > 0:
        radius = component.getAftShoulderRadius()
        parts.append(
            {
                "shape": "tube",
                "role": "inner",
                "outer_r": radius * MM_PER_M,
                "inner_r": max(radius - component.getAftShoulderThickness(), 0.0) * MM_PER_M,
                "length": aft * MM_PER_M,
                "offset": component.getLength() * MM_PER_M,
            }
        )
    # A flipped nose cone has its shoulder at the fore end, so the fore shoulder is checked for every kind.
    if component.getForeShoulderLength() > 0:
        fore = component.getForeShoulderLength()
        radius = component.getForeShoulderRadius()
        parts.append(
            {
                "shape": "tube",
                "role": "inner",
                "outer_r": radius * MM_PER_M,
                "inner_r": max(radius - component.getForeShoulderThickness(), 0.0) * MM_PER_M,
                "length": fore * MM_PER_M,
                "offset": -fore * MM_PER_M,
            }
        )
    return parts


def _component_parts(component: Any) -> list[dict[str, Any]]:
    """Describe one component's shape in its own local frame.

    Args:
        component: An OpenRocket component.

    Returns:
        The component's parts. Components with no drawn shape give none.
    """
    kind = class_name(component)
    if kind in SHELL_KINDS:
        return _shell_parts(component)
    if hasattr(component, "getFinPoints"):
        points = [(p.y * MM_PER_M, -p.x * MM_PER_M) for p in component.getFinPoints()]
        return [
            {
                "shape": "fin",
                "points": points,
                "thickness": component.getThickness() * MM_PER_M,
                "cant": math.degrees(component.getCantAngle()),
                "chord": component.getLength() * MM_PER_M,
            }
        ]
    if kind in TUBE_KINDS:
        return [
            {
                "shape": "tube",
                "outer_r": component.getOuterRadius() * MM_PER_M,
                "inner_r": component.getInnerRadius() * MM_PER_M,
                "length": component.getLength() * MM_PER_M,
                "offset": 0.0,
            }
        ]
    if kind in MASS_KINDS:
        return [
            {
                "shape": "tube",
                "outer_r": component.getRadius() * MM_PER_M,
                "inner_r": 0.0,
                "length": component.getLength() * MM_PER_M,
                "offset": 0.0,
            }
        ]
    if kind == "RailButton":
        return [
            {
                "shape": "button",
                "radius": component.getOuterDiameter() / 2 * MM_PER_M,
                "height": component.getTotalHeight() * MM_PER_M,
            }
        ]
    return []


def _motor_parts(rocket: Any, zero: Any, unit_y: Any) -> list[dict[str, Any]]:
    """Describe each active motor as a solid cylinder at its mount.

    Args:
        rocket: The OpenRocket rocket.
        zero: OpenRocket's zero coordinate.
        unit_y: OpenRocket's unit +y coordinate.

    Returns:
        One placed part per motor instance.
    """
    configuration = rocket.getSelectedConfiguration()
    contexts = configuration.getActiveInstances()
    parts = []
    for motor_config in configuration.getActiveMotors():
        mount, motor = motor_config.getMount(), motor_config.getMotor()
        # The motor's aft end sits past the mount's aft end by the overhang.
        front = mount.getLength() + mount.getMotorOverhang() - motor.getLength()
        for context in contexts.get(mount) or []:
            part = {
                "kind": "Motor",
                "shape": "tube",
                "outer_r": motor.getDiameter() / 2 * MM_PER_M,
                "inner_r": 0.0,
                "length": motor.getLength() * MM_PER_M,
                "offset": front * MM_PER_M,
            }
            parts.append({**part, **_placement(context.transform, zero, unit_y)})
    return parts


def rocket_parts(helper: Any, ork: Path) -> list[dict[str, Any]]:
    """Load a design file and describe every component instance as a placed 3D part.

    Args:
        helper: Interface from an active OpenRocket worker.
        ork: The .ork file.

    Returns:
        One entry per part: the component's class, its shape in Sculta millimetres, its origin, and its
        turn about the rocket axis.

    Raises:
        ImportError: JPype is not installed.
    """
    if jpype is None:
        raise ImportError("Install orhelper (with JPype) to build rocket models.")
    coordinate = jpype.JClass("info.openrocket.core.util.Coordinate")
    zero, unit_y = coordinate.ZERO, coordinate(0.0, 1.0, 0.0)
    rocket = helper.load_doc(str(ork)).getRocket()
    parts: list[dict[str, Any]] = []
    skipped: set[str] = set()
    for entry in rocket.getSelectedConfiguration().getActiveInstances().entrySet():
        component = entry.getKey()
        shapes = _component_parts(component)
        if not shapes and class_name(component) not in UNDRAWN_KINDS:
            skipped.add(class_name(component))
        for context in entry.getValue():
            placed = _placement(context.transform, zero, unit_y)
            parts.extend({"kind": class_name(component), **shape, **placed} for shape in shapes)
    if skipped:
        print(f"The 3D model of {ork} leaves out: {', '.join(sorted(skipped))}")
    return parts + _motor_parts(rocket, zero, unit_y)


def _number(value: float) -> str:
    """Format a number for a Sculta script.

    Args:
        value: A length in millimetres, an angle in degrees or a colour value from 0 to 1.

    Returns:
        The value with at most three decimals.
    """
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _points(points: list[tuple[float, float]]) -> str:
    """Format 2D points as a Sculta list.

    Args:
        points: (a, b) pairs.

    Returns:
        The points in Sculta syntax.
    """
    return "[" + ", ".join(f"({_number(a)}, {_number(b)})" for a, b in points) + "]"


def _role(part: dict[str, Any]) -> str:
    """Name the viewer role of a part.

    Args:
        part: A placed part.

    Returns:
        `shell` for the outer body, `fin`, `motor`, `fitting` for a launch lug or rail button, or `inner` for the
        other parts inside the body.
    """
    if part.get("role"):
        return part["role"]
    if part["kind"] in SHELL_KINDS:
        return "shell"
    if part["shape"] == "fin":
        return "fin"
    if part["kind"] == "Motor":
        return "motor"
    if part["kind"] in ("LaunchLug", "RailButton"):
        return "fitting"
    return "inner"


def _cut_profile(inner: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Shape the inner cut of a hollow revolved part.

    An open end (inner radius above zero) gets a cut that runs past it, so the cut leaves no skin over it. A closed
    end, such as a hollow nose cone's tip, gets a cut that stops on the axis at the last point with a real radius.
    A cut that reached the outer tip would share one vertex with it, and Sculta rejects that non-manifold result.

    Args:
        inner: (radius, z) points of the inner surface, fore to aft.

    Returns:
        The cut profile, or an empty list when no part of the inner surface has a real radius.
    """
    open_points = [index for index, (radius, _) in enumerate(inner) if radius >= MIN_SIZE_MM]
    if not open_points:
        return []
    first, last = open_points[0], open_points[-1]
    middle = inner[first : last + 1]
    fore_r, fore_z = middle[0]
    aft_r, aft_z = middle[-1]
    fore = [(fore_r, fore_z + CUT_OVERRUN_MM)] if first == 0 else [(0.0, fore_z)]
    aft = [(aft_r, aft_z - CUT_OVERRUN_MM)] if last == len(inner) - 1 else [(0.0, aft_z)]
    return [*fore, *middle, *aft]


def _shape_expression(part: dict[str, Any]) -> str | None:
    """Write a part's shape in its local frame, before placement.

    Args:
        part: A placed part.

    Returns:
        A Sculta expression, or None when the part is too small to mesh.
    """
    segments = MODEL_SEGMENTS
    if part["shape"] == "revolve":
        outer = part["outer"]
        if max(r for r, _ in outer) < MIN_SIZE_MM or abs(outer[0][1] - outer[-1][1]) < MIN_SIZE_MM:
            return None
        expression = f"revolve({_points(outer)}, segs={segments})"
        inner = _cut_profile(part.get("inner") or [])
        if inner:
            expression += f" | cut(revolve({_points(inner)}, segs={segments}))"
        return expression
    if part["shape"] == "tube":
        outer_r, inner_r, length = part["outer_r"], part["inner_r"], part["length"]
        if outer_r < MIN_SIZE_MM or length < MIN_SIZE_MM:
            return None
        base = _number(-part["offset"] - length)
        if inner_r < MIN_SIZE_MM or outer_r - inner_r < MIN_SIZE_MM:
            return f"cyl({_number(outer_r)}, {_number(length)}, segs={segments}, z0={base})"
        body = f"pipe({_number(outer_r)}, {_number(inner_r)}, {_number(length)}, segs={segments})"
        return f"{body} | align_z0({base})"
    if part["shape"] == "fin":
        half = part["thickness"] / 2
        if half * 2 < MIN_SIZE_MM or len(part["points"]) < 3:
            return None
        fin = f"extrude2d({_points(part['points'])}, z0={_number(-half)}, z1={_number(half)}) | rot(90, 0, 0)"
        if abs(part.get("cant", 0.0)) < 1e-6:
            return fin
        # Cant turns the fin about its radial line through the middle of the root chord.
        middle = _number(part["chord"] / 2)
        return f"{fin} | move(0, 0, {middle}) | rot({_number(part['cant'])}, 0, 0) | move(0, 0, -{middle})"
    if part["shape"] == "button":
        if part["radius"] < MIN_SIZE_MM or part["height"] < MIN_SIZE_MM:
            return None
        radius, height = _number(part["radius"]), _number(part["height"])
        return f"cyl({radius}, {height}, segs={MODEL_BUTTON_SEGMENTS}, z0=0) | rot(0, 90, 0)"
    return None


def sculta_script(parts: list[dict[str, Any]]) -> str:
    """Write a Sculta script that builds every part as its own named, coloured scene part.

    Args:
        parts: Placed parts from rocket_parts.

    Returns:
        The script text.
    """
    lines = ['units("mm")']
    for index, part in enumerate(parts):
        expression = _shape_expression(part)
        if expression is None:
            continue
        role = _role(part)
        color = ", ".join(_number(c) for c in MODEL_COLORS.get(part["kind"], MODEL_COLORS["default"]))
        x, y, z = part["at"]
        placement = f"rot(0, 0, {_number(part['turn'])}) | move({_number(x)}, {_number(y)}, {_number(z)})"
        lines.append(f'{role}_{index} = {expression} | {placement} | mat("{part["kind"]}", color=({color}))')
    return "\n".join(lines) + "\n"


class ScultaUnavailableError(RuntimeError):
    """Sculta could not run at all, so no model can be built in this build."""


class ScultaTimeoutError(ScultaUnavailableError):
    """Sculta ran past its time limit."""


def sculta_command() -> list[str] | None:
    """Find the command that runs the pinned Sculta package.

    Returns:
        The npx command line without the script arguments, or None when npx is not installed.
    """
    npx = shutil.which("npx")
    return None if npx is None else [npx, "--yes", SCULTA_PACKAGE]


def _rejection(stdout: str) -> str | None:
    """Read Sculta's reason for rejecting a script from its JSON output.

    Args:
        stdout: What Sculta wrote to standard output.

    Returns:
        The reason, or None when the output is not a Sculta rejection, so Sculta itself did not run.
    """
    try:
        report = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return None
    if not isinstance(report, dict) or report.get("ok") is not False:
        return None
    return str(report.get("error") or "no reason given")


def _stop_group(process: subprocess.Popen[str]) -> None:
    """Stop a process and every process it started.

    Args:
        process: A process started in its own session.
    """
    if _WINDOWS:
        # Windows has no process groups, so taskkill /T stops npx and the node under it.
        with contextlib.suppress(OSError):
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
        return
    # macOS gives EPERM, not ESRCH, when the group holds only zombies, and the caller's own error must win.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)


def _run(command: list[str], timeout: float) -> tuple[int, str, str]:
    """Run a command in its own process group, and stop the whole group when it runs past the time limit.

    npx starts a shell and node under it, so stopping npx alone would leave them running.

    Args:
        command: The command line.
        timeout: The time limit in seconds.

    Returns:
        The exit code, standard output and standard error.

    Raises:
        ScultaUnavailableError: The command could not start.
        ScultaTimeoutError: The command ran past the time limit.
    """
    try:
        # npm can print paths in any language, and the locale encoding (cp1252 on Windows) cannot decode every byte.
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
    except OSError as error:
        raise ScultaUnavailableError(f"npx could not start: {error}") from error
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException as error:
        # A time limit or Ctrl+C must not leave npm or node running, so the whole group stops first.
        _stop_group(process)
        # A child that left the group can keep the pipes open, so the wait for the last output has a limit too.
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.communicate(timeout=SCULTA_STOP_TIMEOUT_S)
        if isinstance(error, subprocess.TimeoutExpired):
            raise ScultaTimeoutError(f"Sculta ran past {timeout:g} s.") from error
        raise
    return process.returncode, stdout, stderr


def check_sculta(timeout: float = SCULTA_FIRST_TIMEOUT_S) -> None:
    """Mesh one small known-good part to show that Sculta runs, before any design is modelled.

    The first run also downloads the package, so it gets the longer time limit, and a failure here is never a
    design's fault.

    Args:
        timeout: Sculta's time limit in seconds.

    Raises:
        ScultaUnavailableError: Sculta could not run or ran past the time limit.
        RuntimeError: Sculta rejected the test part.
        OSError: The temporary folder for the test model could not be made.
    """
    part = {"kind": "Motor", "shape": "tube", "outer_r": 10.0, "inner_r": 0.0, "length": 20.0, "offset": 0.0}
    with TemporaryDirectory(prefix="sculta-check-", ignore_cleanup_errors=True) as temp_dir:
        write_model(
            sculta_script([{**part, "at": (0.0, 0.0, 0.0), "turn": 0.0}]), Path(temp_dir) / "check.glb", timeout
        )


def write_model(script: str, glb: Path, timeout: float = SCULTA_TIMEOUT_S) -> None:
    """Mesh a Sculta script and write the scene as a glTF binary.

    Args:
        script: The Sculta script text.
        glb: The .glb file to write.
        timeout: Sculta's time limit in seconds.

    Raises:
        ScultaUnavailableError: npx is missing, npm or node failed, or a file could not be written.
        ScultaTimeoutError: Sculta ran past its time limit.
        RuntimeError: Sculta rejected the script.
    """
    command = sculta_command()
    if command is None:
        raise ScultaUnavailableError("Install Node.js (npx) to build 3D rocket models.")
    try:
        _mesh(command, script, glb, timeout)
    except OSError as error:
        # A full disk or a locked folder is not the design's fault, so it stops new models like a missing Sculta.
        raise ScultaUnavailableError(f"Could not write the model: {error}") from error


def _mesh(command: list[str], script: str, glb: Path, timeout: float) -> None:
    """Run Sculta on a script in a temporary folder and move the finished model into place.

    Args:
        command: The npx command line for the pinned Sculta package.
        script: The Sculta script text.
        glb: The .glb file to write.
        timeout: Sculta's time limit in seconds.

    Raises:
        ScultaUnavailableError: npm or node failed.
        ScultaTimeoutError: Sculta ran past its time limit.
        RuntimeError: Sculta rejected the script.
        OSError: A file could not be written.
    """
    # A cleanup error must not hide the model result, so it is ignored.
    with TemporaryDirectory(prefix="sculta-", ignore_cleanup_errors=True) as temp_dir:
        source = Path(temp_dir) / "rocket.sculta"
        staged = Path(temp_dir) / "rocket.glb"
        source.write_text(script, encoding="utf-8")
        code, stdout, stderr = _run(
            [*command, "eval", "--strict", "--scene", "--json", "--out", str(staged), str(source)], timeout
        )
        if code != 0 or not staged.is_file():
            reason = _rejection(stdout)
            if reason is None:
                # No Sculta report means npm, the download or node failed, not this design.
                detail = (stderr or stdout).strip().splitlines()[-1:] or ["no output"]
                raise ScultaUnavailableError(f"Sculta did not run: {detail[0]}")
            raise RuntimeError(f"Sculta could not build the rocket model: {reason}")
        glb.parent.mkdir(parents=True, exist_ok=True)
        # Copy beside the target, then rename, so a stopped build never leaves a partial model in the cache.
        partial = glb.with_name(f"{glb.name}.partial")
        try:
            shutil.copyfile(staged, partial)
            partial.replace(glb)
        except OSError:
            partial.unlink(missing_ok=True)
            raise
