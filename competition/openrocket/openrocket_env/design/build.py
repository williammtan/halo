"""Build an OpenRocket 24.12 document from a validated design JSON tree.

The builder only calls setters listed in the registry (openrocket_env.design.schema). After the
whole tree is built it reads every applied field back, because OpenRocket silently clamps values it
does not accept; any change is reported as a design error instead of being flown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from openrocket_env.constants.design import (
    ANGLE_METHODS,
    ANGLE_READBACK_TOLERANCE_RAD,
    AXIAL_FROM,
    CLIPPABLE_SHAPES,
    PLUGGED_DELAY,
    RADIAL_FROM,
    READBACK_ABSOLUTE_TOLERANCE,
    READBACK_RELATIVE_TOLERANCE,
    SHAPE_PARAMETER_RANGES,
)
from openrocket_env.constants.native_presets import OPENROCKET_PRESETS
from openrocket_env.design.catalog import material_json_name, preset_material
from openrocket_env.design.schema import TYPES, Field


class BuildError(ValueError):
    """Report design problems found while building, each with its JSON path."""

    def __init__(self, issues: list[str]) -> None:
        """Keep every issue for the result record.

        Args:
            issues: Messages that start with a JSON path.
        """
        super().__init__("; ".join(issues))
        self.issues = issues


@dataclass
class Applied:
    """Record one field the builder set, for the readback check."""

    path: str
    name: str
    spec: Field
    value: Any
    target: Any


@dataclass
class BuiltDesign:
    """Hold a built document and the map from JSON paths to its components."""

    document: Any
    rocket: Any
    config_id: Any
    components: dict[str, Any] = field(default_factory=dict)
    kinds: dict[str, str] = field(default_factory=dict)
    applied: list[Applied] = field(default_factory=list)


def java_class(core: Any, dotted: str) -> Any:
    """Resolve a class path relative to OpenRocket's core package.

    Args:
        core: Active OpenRocket Java package.
        dotted: Path such as "rocketcomponent.Transition$Shape".

    Returns:
        The Java class.
    """
    node = core
    outer, _, inner = dotted.partition("$")
    for part in outer.split("."):
        node = getattr(node, part)
    return getattr(node, inner) if inner else node


def enum_constant(core: Any, dotted: str, value: str) -> Any:
    """Look up an OpenRocket enum constant from its lowercased JSON name.

    Args:
        core: Active OpenRocket Java package.
        dotted: Enum class path.
        value: Lowercased constant name.

    Returns:
        The Java enum constant.
    """
    return getattr(java_class(core, dotted), value.upper())


def find_material(core: Any, kind: str, value: Any) -> Any:
    """Look up a catalog material by name, or create the custom material a brief allows.

    Args:
        core: Active OpenRocket Java package.
        kind: "bulk", "surface" or "line".
        value: Material name, or {"name", "density"} for a custom material.

    Returns:
        The Java material.

    Raises:
        KeyError: The named material is not in OpenRocket's list.
    """
    if isinstance(value, dict):
        material_type = core.material.Material.Type.valueOf(kind.upper())
        return core.material.Material.newMaterial(material_type, value["name"], float(value["density"]), True)
    databases = core.database.Databases
    for material in getattr(databases, f"{kind.upper()}_MATERIAL"):
        if str(material.getName()) == value:
            return material
    found = preset_material(kind, value)
    if found is None:
        raise KeyError(value)
    material_type = core.material.Material.Type.valueOf(kind.upper())
    return core.material.Material.newMaterial(material_type, found[0], found[1], False)


def to_java(core: Any, spec: Field, value: Any) -> Any:
    """Convert one JSON value to the argument its OpenRocket setter expects.

    Args:
        core: Active OpenRocket Java package.
        spec: Registry entry for the field.
        value: Validated JSON value.

    Returns:
        The setter argument.
    """
    if spec.kind == "dia":
        return 0.5 * float(value)
    if spec.kind == "ang":
        return math.radians(float(value))
    if spec.kind in ("len", "num"):
        return float(value)
    if spec.kind == "enum":
        return enum_constant(core, spec.java_enum or "", value)
    if spec.kind.startswith("mat_"):
        return find_material(core, spec.kind[4:], value)
    return value


def read_field(target: Any, spec: Field, *, auto: bool = False) -> Any:
    """Read a field back through the getter that matches its setter.

    Args:
        target: Java component or options object.
        spec: Registry entry for the field.
        auto: Read the automatic flag instead of the value.

    Returns:
        The raw Java value.

    Raises:
        AttributeError: OpenRocket has no matching getter.
    """
    base = (spec.auto if auto and spec.auto else spec.setter)[3:]
    for prefix in ("get", "is"):
        if hasattr(target, prefix + base):
            return getattr(target, prefix + base)()
    raise AttributeError(f"No getter for {base}.")


def from_java(spec: Field, raw: Any, material_table: dict[str, Any] | None = None) -> Any:
    """Convert a value read from OpenRocket back to its JSON form.

    Args:
        spec: Registry entry for the field.
        raw: Value returned by the getter.
        material_table: A material export for naming materials; defaults to the bundled one.

    Returns:
        The JSON value.
    """
    if spec.kind == "dia":
        return 2.0 * float(raw)
    if spec.kind == "ang":
        return math.degrees(float(raw))
    if spec.kind in ("len", "num"):
        return float(raw)
    if spec.kind == "int":
        return int(raw)
    if spec.kind == "bool":
        return bool(raw)
    if spec.kind == "enum":
        return str(raw.name()).lower()
    if spec.kind.startswith("mat_"):
        return material_json_name(spec.kind[4:], str(raw.getName()), float(raw.getDensity()), material_table)
    return str(raw)


def kept(core: Any, spec: Field, value: Any, raw: Any) -> bool:
    """Check whether OpenRocket kept a requested value.

    Args:
        core: Active OpenRocket Java package.
        spec: Registry entry for the field.
        value: Requested JSON value.
        raw: Value read back from OpenRocket.

    Returns:
        Whether the value read back equals the requested one.
    """
    if spec.kind == "ang":
        # OpenRocket normalises directions into (-180°, 180°], so 270° reads back as -90°: the same angle.
        turn = 2 * math.pi
        difference = (float(raw) - float(to_java(core, spec, value)) + math.pi) % turn - math.pi
        return abs(difference) <= ANGLE_READBACK_TOLERANCE_RAD
    if spec.kind in ("len", "dia", "num"):
        return math.isclose(
            float(raw),
            float(to_java(core, spec, value)),
            rel_tol=READBACK_RELATIVE_TOLERANCE,
            abs_tol=READBACK_ABSOLUTE_TOLERANCE,
        )
    if spec.kind.startswith("mat_"):
        expected = to_java(core, spec, value)
        return str(raw.getName()) == str(expected.getName()) and math.isclose(
            float(raw.getDensity()), float(expected.getDensity())
        )
    if spec.kind == "enum":
        return str(raw.name()).lower() == value
    return raw == value


class _Builder:
    """Build one document; validation has already passed."""

    def __init__(self, core: Any) -> None:
        """Keep the OpenRocket package.

        Args:
            core: Active OpenRocket Java package.
        """
        self.core = core
        self.issues: list[str] = []
        self.inactive: list[Any] = []

    def build(self, design: dict[str, Any]) -> BuiltDesign:
        """Build the document from the design's rocket node.

        Args:
            design: Validated submission with a "rocket" node.

        Returns:
            The built design.

        Raises:
            BuildError: OpenRocket rejected part of the design or changed a value.
        """
        core = self.core
        document = core.document.OpenRocketDocumentFactory.createNewRocket()
        rocket = document.getRocket()
        rocket.removeChild(0)
        config_id = core.rocketcomponent.FlightConfigurationId()
        rocket.createFlightConfiguration(config_id)
        rocket.setSelectedConfiguration(config_id)
        self.built = BuiltDesign(document, rocket, config_id)
        self._node(rocket, design["rocket"], "rocket", "rocket")
        configuration = rocket.getFlightConfiguration(config_id)
        for stage in self.inactive:
            configuration.clearStage(stage.getStageNumber())
        rocket.enableEvents()
        self._check_readback()
        if self.issues:
            raise BuildError(self.issues)
        return self.built

    def _node(self, component: Any, node: dict[str, Any], kind: str, path: str) -> None:
        """Configure one component and build its children.

        Args:
            component: Java component, already attached to its parent.
            node: JSON node.
            kind: Component type.
            path: JSON path of the node.
        """
        self.built.components[path] = component
        self.built.kinds[path] = kind
        spec = TYPES[kind]
        if "preset" in node:
            self._preset(component, node["preset"], f"{path}.preset")
        for name, field_spec in sorted(
            ((name, spec.fields[name]) for name in node if name in spec.fields), key=lambda item: item[1].order
        ):
            value = node[name]
            try:
                if value == "auto" and field_spec.auto:
                    getattr(component, field_spec.auto)(True)
                else:
                    # A setter given the value the automation currently computes returns early and leaves the
                    # automation on (a centering ring's hole then follows whichever inner tube it overlaps), so an
                    # explicit value turns the automation off first.
                    if field_spec.auto:
                        getattr(component, field_spec.auto)(False)
                    getattr(component, field_spec.setter)(to_java(self.core, field_spec, value))
            except Exception as error:
                self.issues.append(f"{path}.{name}: OpenRocket rejected {value!r} ({type(error).__name__})")
                continue
            self.built.applied.append(Applied(path, name, field_spec, value, component))
        self._blocks(component, node, kind, path)
        for index, child in enumerate(node.get("children", [])):
            child_path = f"{path}.children[{index}]"
            java = getattr(self.core.rocketcomponent, TYPES[child["type"]].java)()
            if not component.isCompatible(java):
                self.issues.append(f"{child_path}: OpenRocket refuses {child['type']} inside {kind}")
                continue
            component.addChild(java)
            self._node(java, child, child["type"], child_path)

    def _preset(self, component: Any, preset_id: str, path: str) -> None:
        """Load one Parts Library preset before the explicit fields.

        Args:
            component: Java component.
            preset_id: Parts Library ID.
            path: JSON path for errors.
        """
        entry = OPENROCKET_PRESETS[preset_id]
        dao = self.core.startup.Application.getComponentPresetDao()
        for option in dao.find(entry["manufacturer"], entry["part_number"]):
            if str(option.getDigest()) == entry["digest"] and option.getType() == component.getPresetType():
                component.loadPreset(option)
                return
        self.issues.append(f"{path}: OpenRocket has no preset {preset_id} for this component type")

    def _blocks(self, c: Any, node: dict[str, Any], kind: str, path: str) -> None:
        """Apply the structured blocks of one node.

        Args:
            c: Java component.
            node: JSON node.
            kind: Component type.
            path: JSON path of the node.
        """
        rc = self.core.rocketcomponent
        if "position" in node:
            c.setAxialMethod(getattr(rc.position.AxialMethod, AXIAL_FROM[node["position"]["from"]]))
            c.setAxialOffset(float(node["position"].get("offset_m", 0.0)))
        if "radial" in node:
            c.setRadiusMethod(getattr(rc.position.RadiusMethod, RADIAL_FROM[node["radial"]["from"]]))
            c.setRadiusOffset(float(node["radial"].get("offset_m", 0.0)))
        if "angle" in node:
            c.setAngleMethod(getattr(rc.position.AngleMethod, ANGLE_METHODS[node["angle"].get("method", "relative")]))
            c.setAngleOffset(math.radians(float(node["angle"].get("offset_deg", 0.0))))
        if "instances" in node:
            c.setInstanceCount(int(node["instances"]["count"]))
            if "separation_m" in node["instances"]:
                c.setInstanceSeparation(float(node["instances"]["separation_m"]))
        if "cluster" in node:
            layouts = {str(layout.getXMLName()): layout for layout in rc.ClusterConfiguration.CONFIGURATIONS}
            c.setClusterConfiguration(layouts[node["cluster"]])
        if "points" in node:
            try:
                c.setPoints([self.core.util.Coordinate(float(x), float(y)) for x, y in node["points"]])
            except Exception as error:
                self.issues.append(f"{path}.points: OpenRocket rejected the outline ({type(error).__name__})")
        if "appearance" in node:
            color = node["appearance"]["color"].lstrip("#")
            red, green, blue = (int(color[i : i + 2], 16) for i in (0, 2, 4))
            c.setColor(self.core.util.ORColor(red, green, blue, 255))
        if "overrides" in node:
            self._overrides(c, node["overrides"])
        if "deploy" in node:
            block = node["deploy"]
            config = c.getDeploymentConfigurations().getDefault()
            config.setDeployEvent(
                enum_constant(self.core, "rocketcomponent.DeploymentConfiguration$DeployEvent", block["event"])
            )
            if "altitude_m" in block:
                config.setDeployAltitude(float(block["altitude_m"]))
            config.setDeployDelay(float(block.get("delay_s", 0.0)))
        if "separation" in node:
            block = node["separation"]
            config = c.getSeparationConfigurations().getDefault()
            config.setSeparationEvent(
                enum_constant(self.core, "rocketcomponent.StageSeparationConfiguration$SeparationEvent", block["event"])
            )
            if "altitude_m" in block:
                config.setSeparationAltitude(float(block["altitude_m"]))
            config.setSeparationDelay(float(block.get("delay_s", 0.0)))
        if node.get("active") is False:
            self.inactive.append(c)
        if "motor_mount" in node:
            self._motor(c, node["motor_mount"], f"{path}.motor_mount")

    @staticmethod
    def _overrides(c: Any, block: dict[str, Any]) -> None:
        """Apply an overrides block the brief allows.

        Args:
            c: Java component.
            block: The overrides block.
        """
        if "mass_kg" in block:
            c.setMassOverridden(True)
            c.setOverrideMass(float(block["mass_kg"]))
        if "cg_m" in block:
            c.setCGOverridden(True)
            c.setOverrideCGX(float(block["cg_m"]))
        if "cd" in block:
            c.setCDOverridden(True)
            c.setOverrideCD(float(block["cd"]))
        c.setSubcomponentsOverriddenMass(bool(block.get("children_mass", False)))
        c.setSubcomponentsOverriddenCG(bool(block.get("children_cg", False)))
        c.setSubcomponentsOverriddenCD(bool(block.get("children_cd", False)))

    def _motor(self, mount: Any, block: dict[str, Any], path: str) -> None:
        """Make a tube a motor mount and load its motor into the flight configuration.

        Args:
            mount: Body tube or inner tube.
            block: The motor_mount block, already validated against the motor list.
            path: JSON path for errors.
        """
        mount.setMotorMount(True)
        mount.setMotorOverhang(float(block.get("overhang_m", 0.0)))
        if "motor" not in block:
            return
        shared = motor_by_digest(self.core, block["motor"]["digest"])
        motor = None if shared is None else own_copy(self.core, shared)
        if motor is None:
            self.issues.append(f"{path}.motor: OpenRocket's database has no thrust curve {block['motor']['digest']}")
            return
        delay = block.get("ejection_delay_s", PLUGGED_DELAY)
        config = self.core.motor.MotorConfiguration(mount, self.built.config_id)
        config.setMotor(motor)
        config.setEjectionDelay(math.inf if delay == PLUGGED_DELAY else float(delay))
        ignition = block.get("ignition", {})
        config.setIgnitionEvent(enum_constant(self.core, "motor.IgnitionEvent", ignition.get("event", "automatic")))
        config.setIgnitionDelay(float(ignition.get("delay_s", 0.0)))
        mount.setMotorConfig(config, self.built.config_id)

    def _check_readback(self) -> None:
        """Report every applied field whose value OpenRocket did not keep."""
        filled = {a.path for a in self.built.applied if a.name == "filled" and a.value is True}
        for applied in self.built.applied:
            # A solid part has no wall: OpenRocket ignores (and may trim) its wall thickness.
            if applied.name == "wall_thickness_m" and applied.path in filled:
                continue
            auto = applied.value == "auto" and applied.spec.auto is not None
            raw = read_field(applied.target, applied.spec, auto=auto)
            if auto:
                if not bool(raw):
                    self.issues.append(f'{applied.path}.{applied.name}: OpenRocket did not accept "auto" here')
            elif not kept(self.core, applied.spec, applied.value, raw):
                shown = from_java(applied.spec, raw)
                self.issues.append(
                    f"{applied.path}.{applied.name}: OpenRocket changed {applied.value!r} to {shown!r}; "
                    "the value conflicts with the part's other sizes"
                )


_MOTORS_BY_DIGEST: dict[int, dict[str, Any]] = {}


def motor_by_digest(core: Any, digest: str) -> Any:
    """Find a thrust curve in OpenRocket's motor database by its digest.

    Args:
        core: Active OpenRocket Java package.
        digest: Thrust-curve digest from the motor list, or a unique prefix of it.

    Returns:
        The Java motor, or None if the database lacks it.
    """
    key = id(core)
    if key not in _MOTORS_BY_DIGEST:
        _MOTORS_BY_DIGEST[key] = {
            str(curve.getDigest()): curve
            for motor_set in core.startup.Application.getMotorSetDatabase().getMotorSets()
            for curve in motor_set.getMotors()
        }
    table = _MOTORS_BY_DIGEST[key]
    if digest in table:
        return table[digest]
    # Designs may cite the digest prefix that search_motors shows; the validator checked it is unique.
    matches = {full for full in table if full.startswith(digest.lower())}
    return table[matches.pop()] if len(matches) == 1 else None


def own_copy(core: Any, motor: Any) -> Any:
    """Copy a motor so that its mount does not share the Java object with another mount.

    OpenRocket 24.12's MassCalculation finds a motor's burn state by object identity. When two
    mounts use the same motor object, it can pick the other mount's state, so a burning motor keeps
    its propellant mass and flights become irreproducible. Each mount therefore gets its own copy,
    rebuilt field by field with OpenRocket's ThrustCurveMotor.Builder.

    Args:
        core: Active OpenRocket Java package.
        motor: Motor object from OpenRocket's database.

    Returns:
        An equal motor that is a distinct Java object.
    """
    builder = core.motor.ThrustCurveMotor.Builder()
    builder.setManufacturer(motor.getManufacturer())
    builder.setDesignation(motor.getDesignation())
    builder.setCommonName(motor.getCommonName())
    builder.setDescription(motor.getDescription())
    builder.setMotorType(motor.getMotorType())
    builder.setStandardDelays(motor.getStandardDelays())
    builder.setDiameter(motor.getDiameter())
    builder.setLength(motor.getLength())
    builder.setTimePoints(motor.getTimePoints())
    builder.setThrustPoints(motor.getThrustPoints())
    builder.setCGPoints(motor.getCGPoints())
    builder.setDigest(motor.getDigest())
    builder.setCode(motor.getCode())
    builder.setCaseInfo(motor.getCaseInfo())
    builder.setPropellantInfo(motor.getPropellantInfo())
    builder.setInitialMass(motor.getInitialMass())
    builder.setAvailability(motor.isAvailable())
    copy = builder.build()
    if str(copy.getDigest()) != str(motor.getDigest()) or float(copy.getTotalImpulseEstimate()) != float(
        motor.getTotalImpulseEstimate()
    ):
        raise RuntimeError(f"Copying motor {motor.getDigest()} changed it.")
    return copy


def build_design(core: Any, design: dict[str, Any]) -> BuiltDesign:
    """Build a validated design into an OpenRocket document.

    Args:
        core: Active OpenRocket Java package.
        design: Submission that passed openrocket_env.design.parse.validate_design.

    Returns:
        The built design with its component map.

    Raises:
        BuildError: OpenRocket rejected part of the design or changed a value.
    """
    return _Builder(core).build(design)


def read_node(component: Any, kind: str, material_table: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read a component's registry fields back as a design JSON node that validates.

    Args:
        component: Java component.
        kind: Its component type.
        material_table: A material export for naming materials; defaults to the bundled one.

    Returns:
        The node in JSON units, without fields that do not apply to its other values.
    """
    node: dict[str, Any] = {"type": kind}
    for name, spec in TYPES[kind].fields.items():
        if spec.kind == "str" or spec.gated:
            continue
        try:
            if spec.auto and bool(read_field(component, spec, auto=True)):
                node[name] = "auto"
                continue
            node[name] = from_java(spec, read_field(component, spec), material_table)
        except AttributeError:
            continue
    return _consistent(node)


def _consistent(node: dict[str, Any]) -> dict[str, Any]:
    """Drop fields that OpenRocket stores but that do not apply to the node's other values.

    Args:
        node: Node read from a component.

    Returns:
        The same node without inapplicable or duplicate fields.
    """
    shape = node.get("shape")
    if shape is not None and SHAPE_PARAMETER_RANGES.get(shape) is None:
        node.pop("shape_parameter", None)
    if shape not in CLIPPABLE_SHAPES or not node.get("clipped"):
        node.pop("clipped", None)
    if not node.get("tab_height_m"):
        for name in ("tab_height_m", "tab_length_m", "tab_offset_m", "tab_offset_from"):
            node.pop(name, None)
    # Keep one field of each pair that describes the same quantity.
    node.pop("sweep_angle_deg", None)
    node.pop("density_kg_m3", None)
    return node
