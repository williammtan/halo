"""Declare every design JSON field and block, and the OpenRocket 24.12 call each one maps to.

This registry is the single source of truth for validation, building, the read-only catalog, and
the documentation. It was checked against every public setter in OpenRocket 24.12 and against the
editor panels and file loader at tag release-24.12 (see docs/DESIGN_JSON_PROPOSAL.md, section 13).
"""

from dataclasses import dataclass

from openrocket_env.constants.design import (
    CROSS_SECTIONS,
    DESIGN_TYPES,
    FINISHES,
    MASS_TYPES,
    REFERENCE_TYPES,
    SHAPES,
    TAB_OFFSET_FROM,
)

# Kinds and their units: "len" metres, "dia" metres halved into OpenRocket's radius, "ang" degrees
# converted to radians, "num" plain number, "int", "bool", "str", "enum", and "mat_bulk",
# "mat_surface", "mat_line" for material names.
UNITS = {"len": "m", "dia": "m", "ang": "deg", "num": "", "int": "", "bool": "", "str": "", "enum": ""}


@dataclass(frozen=True)
class Field:
    """Describe one scalar field and how the builder applies it."""

    setter: str
    kind: str
    doc: str
    low: float | None = None
    high: float | None = None
    low_inclusive: bool = True
    auto: str | None = None
    choices: tuple[str, ...] = ()
    java_enum: str | None = None
    order: int = 5
    gated: str | None = None
    unit: str | None = None


@dataclass(frozen=True)
class ComponentType:
    """Describe one component type: its Java class, fields, blocks, children, and preset type."""

    java: str
    doc: str
    fields: dict[str, Field]
    blocks: frozenset[str]
    children: tuple[str, ...] = ()
    preset_type: str | None = None


SHAPE_ENUM = "rocketcomponent.Transition$Shape"
FINISH_ENUM = "rocketcomponent.ExternalComponent$Finish"


def _len(setter: str, doc: str, low: float = 0.0, *, inclusive: bool = False, **extra: object) -> Field:
    """Build a length field that must be positive unless stated otherwise.

    Args:
        setter: OpenRocket setter name.
        doc: One-line meaning.
        low: Lowest allowed value.
        inclusive: Allow the lowest value itself.
        **extra: Other Field options.

    Returns:
        The field description.
    """
    return Field(setter, "len", doc, low=low, low_inclusive=inclusive, **extra)  # ty: ignore[invalid-argument-type]


def _dia(setter: str, doc: str, low: float = 0.0, *, inclusive: bool = False, **extra: object) -> Field:
    """Build a diameter field, applied to OpenRocket as a radius.

    Args:
        setter: OpenRocket setter name taking a radius.
        doc: One-line meaning.
        low: Lowest allowed diameter.
        inclusive: Allow the lowest value itself.
        **extra: Other Field options.

    Returns:
        The field description.
    """
    return Field(setter, "dia", doc, low=low, low_inclusive=inclusive, **extra)  # ty: ignore[invalid-argument-type]


def _enum(setter: str, doc: str, choices: tuple[str, ...], java_enum: str, order: int = 5, **extra: object) -> Field:
    """Build a field that takes one value from a fixed list.

    Args:
        setter: OpenRocket setter name.
        doc: One-line meaning.
        choices: Allowed JSON values.
        java_enum: OpenRocket enum class path relative to the core package.
        order: Application order; lower values apply first.
        **extra: Other Field options.

    Returns:
        The field description.
    """
    return Field(setter, "enum", doc, choices=choices, java_enum=java_enum, order=order, **extra)  # ty: ignore[invalid-argument-type]


NAME = {
    "name": Field("setName", "str", "Component name; give every part a distinct name."),
    "comment": Field("setComment", "str", "Free text comment."),
}
FINISH = {"finish": _enum("setFinish", "Surface finish.", FINISHES, FINISH_ENUM)}
BULK = {"material": Field("setMaterial", "mat_bulk", "Structural material (bulk material list).")}
OFF_AXIS = {
    "radial_position_m": _len("setRadialPosition", "Distance from the parent's axis.", inclusive=True),
    "radial_direction_deg": Field("setRadialDirection", "ang", "Direction of the radial offset around the axis."),
}
PACKED = {
    "packed_length_m": _len("setLength", "Length when packed."),
    # OpenRocket stores a packed part's volume as radius squared times length and derives the length from it
    # under an automatic radius, so the length must be set before the radius, whatever order the keys arrive in.
    "packed_diameter_m": _dia("setRadius", "Diameter when packed.", auto="setRadiusAutomatic", order=6),
}

_SHELL = {
    "shape": _enum("setShapeType", "Profile shape.", SHAPES, SHAPE_ENUM, order=0),
    "shape_parameter": Field(
        "setShapeParameter", "num", "Shape refinement; range depends on the shape.", order=1, low=0.0, high=1.0
    ),
    "length_m": _len("setLength", "Length."),
    "wall_thickness_m": _len("setThickness", "Wall thickness.", order=8),
    # OpenRocket's setThickness makes a part hollow, so filled is applied after the wall thickness (order 8).
    "filled": Field("setFilled", "bool", "Solid instead of hollow.", order=10),
    **BULK,
    **FINISH,
}
_FIN = {
    "fin_count": Field("setFinCount", "int", "Number of fins.", low=1, high=8),
    "thickness_m": _len("setThickness", "Fin thickness."),
    "cross_section": _enum(
        "setCrossSection", "Fin cross-section.", CROSS_SECTIONS, "rocketcomponent.FinSet$CrossSection"
    ),
    "cant_angle_deg": Field("setCantAngle", "ang", "Cant angle.", low=-15.0, high=15.0),
    "fillet_radius_m": _len("setFilletRadius", "Root fillet radius.", inclusive=True),
    "fillet_material": Field("setFilletMaterial", "mat_bulk", "Fillet material (bulk material list)."),
    "tab_height_m": _len("setTabHeight", "Height of the fin tab through the body wall.", inclusive=True),
    "tab_length_m": _len("setTabLength", "Length of the fin tab along the root.", inclusive=True),
    "tab_offset_m": Field("setTabOffset", "len", "Tab position along the root, from tab_offset_from.", order=7),
    "tab_offset_from": _enum(
        "setTabOffsetMethod",
        "Where tab_offset_m is measured from.",
        TAB_OFFSET_FROM,
        "rocketcomponent.position.AxialMethod",
        order=6,
    ),
    **BULK,
    **FINISH,
}
_RING = {
    "length_m": _len("setLength", "Length."),
    "outer_diameter_m": _dia("setOuterRadius", "Outer diameter.", auto="setOuterRadiusAutomatic"),
    **BULK,
    **OFF_AXIS,
}
_RECOVERY = {
    "cd": Field(
        "setCD",
        "num",
        'Drag coefficient; "auto" computes it.',
        low=0.0,
        low_inclusive=False,
        auto="setCDAutomatic",
        gated="manual_drag",
    ),
    **OFF_AXIS,
    **PACKED,
}
_SHOULDER = {
    "length_m": "Shoulder length.",
    "diameter_m": "Shoulder outer diameter.",
    "thickness_m": "Shoulder wall thickness.",
}

INTERNAL = (
    "inner_tube",
    "tube_coupler",
    "centering_ring",
    "bulkhead",
    "engine_block",
    "parachute",
    "streamer",
    "shock_cord",
    "mass_component",
)
ON_BODY_TUBE = (
    "trapezoidal_fin_set",
    "elliptical_fin_set",
    "freeform_fin_set",
    "tube_fin_set",
    "launch_lug",
    "rail_button",
    "booster",
    "pod_set",
)
AIRFRAME = ("nose_cone", "body_tube", "transition")


def _shoulders(prefix: str, setter_prefix: str) -> dict[str, Field]:
    """Build the four shoulder fields for one end of a nose cone or transition.

    Args:
        prefix: JSON prefix, such as "fore_shoulder_".
        setter_prefix: Setter prefix, such as "setForeShoulder".

    Returns:
        The shoulder fields.
    """
    return {
        f"{prefix}length_m": _len(f"{setter_prefix}Length", _SHOULDER["length_m"], inclusive=True),
        # A shoulder is clamped to its part's diameter, and its thickness to the shoulder, so they apply later.
        f"{prefix}diameter_m": _dia(f"{setter_prefix}Radius", _SHOULDER["diameter_m"], inclusive=True, order=8),
        f"{prefix}thickness_m": _len(f"{setter_prefix}Thickness", _SHOULDER["thickness_m"], inclusive=True, order=9),
        f"{prefix}capped": Field(f"{setter_prefix}Capped", "bool", "Closed end on the shoulder."),
    }


TYPES: dict[str, ComponentType] = {
    "rocket": ComponentType(
        "Rocket",
        "The whole design. Holds stages from the nose end down.",
        {
            **NAME,
            "designer": Field("setDesigner", "str", "Designer."),
            "revision": Field("setRevision", "str", "Revision."),
            "kit_name": Field("setKitName", "str", "Kit name."),
            "design_type": _enum("setDesignType", "Design type.", DESIGN_TYPES, "rocketcomponent.DesignType"),
            "reference_type": _enum(
                "setReferenceType",
                "Length used to express stability in calibers.",
                REFERENCE_TYPES,
                "rocketcomponent.ReferenceType",
                gated="reference_length",
            ),
            "custom_reference_length_m": _len(
                "setCustomReferenceLength", "Reference length when reference_type is custom.", gated="reference_length"
            ),
        },
        frozenset({"appearance", "overrides"}),
        ("stage",),
    ),
    "stage": ComponentType(
        "AxialStage",
        "A stage in the main stack. Holds airframe sections joined end to end.",
        dict(NAME),
        frozenset({"separation", "active", "appearance", "overrides"}),
        AIRFRAME,
    ),
    "booster": ComponentType(
        "ParallelStage",
        "Strap-on stage(s) attached to a body tube; can carry motors and separate.",
        dict(NAME),
        frozenset({"separation", "active", "position", "radial", "angle", "instances", "appearance", "overrides"}),
        AIRFRAME,
    ),
    "pod_set": ComponentType(
        "PodSet",
        "Side pods attached to a body tube; they stay attached.",
        dict(NAME),
        frozenset({"position", "radial", "angle", "instances", "appearance", "overrides"}),
        AIRFRAME,
    ),
    "nose_cone": ComponentType(
        "NoseCone",
        "Front cone of a stack. With flipped, a tail cone.",
        {
            **NAME,
            **_SHELL,
            "flipped": Field("setFlipped", "bool", "Turn the nose cone into a tail cone.", order=0),
            "base_diameter_m": _dia("setBaseRadius", "Diameter at the base.", auto="setBaseRadiusAutomatic"),
            **_shoulders("shoulder_", "setShoulder"),
        },
        frozenset({"preset", "appearance", "overrides"}),
        (*INTERNAL, "freeform_fin_set"),
        "NOSE_CONE",
    ),
    "transition": ComponentType(
        "Transition",
        "Shoulder or boattail between two diameters.",
        {
            **NAME,
            **_SHELL,
            "clipped": Field("setClipped", "bool", "Clip the shape (ellipsoid and power only)."),
            "fore_diameter_m": _dia("setForeRadius", "Front diameter.", inclusive=True, auto="setForeRadiusAutomatic"),
            "aft_diameter_m": _dia("setAftRadius", "Aft diameter.", inclusive=True, auto="setAftRadiusAutomatic"),
            **_shoulders("fore_shoulder_", "setForeShoulder"),
            **_shoulders("aft_shoulder_", "setAftShoulder"),
        },
        frozenset({"preset", "appearance", "overrides"}),
        (*INTERNAL, "freeform_fin_set"),
        "TRANSITION",
    ),
    "body_tube": ComponentType(
        "BodyTube",
        "Airframe tube. Holds fins, guides, internal parts, recovery, boosters and pods.",
        {
            **NAME,
            "length_m": _len("setLength", "Length."),
            "outer_diameter_m": _dia("setOuterRadius", "Outer diameter.", auto="setOuterRadiusAutomatic"),
            "wall_thickness_m": _len("setThickness", "Wall thickness.", order=8),
            "filled": Field("setFilled", "bool", "Solid tube.", order=10),
            **BULK,
            **FINISH,
        },
        frozenset({"motor_mount", "preset", "appearance", "overrides"}),
        (*ON_BODY_TUBE, *INTERNAL),
        "BODY_TUBE",
    ),
    "trapezoidal_fin_set": ComponentType(
        "TrapezoidFinSet",
        "Trapezoidal fins on the body surface.",
        {
            **NAME,
            **_FIN,
            "root_chord_m": _len("setRootChord", "Root chord."),
            "tip_chord_m": _len("setTipChord", "Tip chord.", inclusive=True),
            "height_m": _len("setHeight", "Fin height (span)."),
            "sweep_m": Field("setSweep", "len", "How far the tip's leading edge sits behind the root's."),
            # OpenRocket stores the sweep as a length from the current height, so the angle applies after it.
            "sweep_angle_deg": Field(
                "setSweepAngle", "ang", "Leading-edge sweep angle.", low=-89.0, high=89.0, order=8
            ),
        },
        frozenset({"position", "angle", "appearance", "overrides"}),
    ),
    "elliptical_fin_set": ComponentType(
        "EllipticalFinSet",
        "Elliptical fins on the body surface.",
        {
            **NAME,
            **_FIN,
            "root_chord_m": _len("setLength", "Root chord."),
            "height_m": _len("setHeight", "Fin height (span)."),
        },
        frozenset({"position", "angle", "appearance", "overrides"}),
    ),
    "freeform_fin_set": ComponentType(
        "FreeformFinSet",
        "Fins with an outline given as points.",
        {**NAME, **_FIN},
        frozenset({"position", "angle", "points", "appearance", "overrides"}),
    ),
    "tube_fin_set": ComponentType(
        "TubeFinSet",
        "Fins made of tubes around the body.",
        {
            **NAME,
            "fin_count": Field("setFinCount", "int", "Number of tubes.", low=1, high=8),
            "length_m": _len("setLength", "Length."),
            "outer_diameter_m": _dia("setOuterRadius", "Outer diameter.", auto="setOuterRadiusAutomatic"),
            "wall_thickness_m": _len("setThickness", "Wall thickness.", order=8),
            **BULK,
            **FINISH,
        },
        frozenset({"position", "angle", "preset", "appearance", "overrides"}),
        preset_type="BODY_TUBE",
    ),
    "launch_lug": ComponentType(
        "LaunchLug",
        "Tube-style launch guide.",
        {
            **NAME,
            "length_m": _len("setLength", "Length."),
            "outer_diameter_m": _dia("setOuterRadius", "Outer diameter."),
            "wall_thickness_m": _len("setThickness", "Wall thickness.", order=8),
            **BULK,
            **FINISH,
        },
        frozenset({"position", "angle", "instances", "preset", "appearance", "overrides"}),
        preset_type="LAUNCH_LUG",
    ),
    "rail_button": ComponentType(
        "RailButton",
        "Button-style launch guide.",
        {
            **NAME,
            "outer_diameter_m": _len("setOuterDiameter", "Flange outer diameter."),
            "inner_diameter_m": _len("setInnerDiameter", "Waist diameter.", order=8),
            "total_height_m": _len("setTotalHeight", "Total height; at least base plus flange."),
            "base_height_m": _len("setBaseHeight", "Base height.", inclusive=True),
            "flange_height_m": _len("setFlangeHeight", "Flange height.", inclusive=True),
            "screw_height_m": _len("setScrewHeight", "Screw head height.", inclusive=True),
            **BULK,
            **FINISH,
        },
        frozenset({"position", "angle", "instances", "preset", "appearance", "overrides"}),
        preset_type="RAIL_BUTTON",
    ),
    "inner_tube": ComponentType(
        "InnerTube",
        "Tube inside another part; usually a motor mount. Can be clustered.",
        {
            **NAME,
            "length_m": _len("setLength", "Length."),
            "outer_diameter_m": _dia("setOuterRadius", "Outer diameter."),
            "wall_thickness_m": _len("setThickness", "Wall thickness.", order=8),
            **BULK,
            "cluster_scale": Field(
                "setClusterScale",
                "num",
                "Cluster spacing in tube diameters (1 = touching).",
                low=0.0,
                low_inclusive=False,
            ),
            "cluster_rotation_deg": Field("setClusterRotation", "ang", "Rotation of the cluster pattern."),
            **OFF_AXIS,
        },
        frozenset({"position", "cluster", "motor_mount", "preset", "appearance", "overrides"}),
        INTERNAL,
        "BODY_TUBE",
    ),
    "tube_coupler": ComponentType(
        "TubeCoupler",
        "Connector tube between airframe sections.",
        {**NAME, **_RING, "wall_thickness_m": _len("setThickness", "Wall thickness.", order=8)},
        frozenset({"position", "preset", "appearance", "overrides"}),
        INTERNAL,
        "TUBE_COUPLER",
    ),
    "centering_ring": ComponentType(
        "CenteringRing",
        "Ring between an inner tube and the airframe.",
        {
            **NAME,
            **_RING,
            "inner_diameter_m": _dia("setInnerRadius", "Inner diameter.", auto="setInnerRadiusAutomatic", order=8),
        },
        frozenset({"position", "instances", "preset", "appearance", "overrides"}),
        preset_type="CENTERING_RING",
    ),
    "bulkhead": ComponentType(
        "Bulkhead",
        "Solid internal partition.",
        {**NAME, **_RING},
        frozenset({"position", "instances", "preset", "appearance", "overrides"}),
        preset_type="BULK_HEAD",
    ),
    "engine_block": ComponentType(
        "EngineBlock",
        "Thrust ring that stops the motor sliding forward.",
        {**NAME, **_RING, "wall_thickness_m": _len("setThickness", "Wall thickness.", order=8)},
        frozenset({"position", "preset", "appearance", "overrides"}),
        preset_type="ENGINE_BLOCK",
    ),
    "parachute": ComponentType(
        "Parachute",
        "Canopy recovery device.",
        {
            **NAME,
            **_RECOVERY,
            "diameter_m": _len("setDiameter", "Canopy diameter."),
            "material": Field("setMaterial", "mat_surface", "Canopy material (surface material list)."),
            "line_count": Field("setLineCount", "int", "Number of shroud lines.", low=0),
            "line_length_m": _len("setLineLength", "Shroud line length.", inclusive=True),
            "line_material": Field("setLineMaterial", "mat_line", "Shroud line material (line material list)."),
        },
        frozenset({"position", "deploy", "preset", "appearance", "overrides"}),
        preset_type="PARACHUTE",
    ),
    "streamer": ComponentType(
        "Streamer",
        "Strip recovery device.",
        {
            **NAME,
            **_RECOVERY,
            "strip_length_m": _len("setStripLength", "Strip length."),
            "strip_width_m": _len("setStripWidth", "Strip width."),
            "material": Field("setMaterial", "mat_surface", "Strip material (surface material list)."),
        },
        frozenset({"position", "deploy", "preset", "appearance", "overrides"}),
        preset_type="STREAMER",
    ),
    "shock_cord": ComponentType(
        "ShockCord",
        "Tether between parts of the rocket.",
        {
            **NAME,
            **OFF_AXIS,
            **PACKED,
            "cord_length_m": _len("setCordLength", "Cord length.", inclusive=True),
            "material": Field("setMaterial", "mat_line", "Cord material (line material list)."),
        },
        frozenset({"position", "appearance", "overrides"}),
    ),
    "mass_component": ComponentType(
        "MassComponent",
        "A mass such as a payload, electronics or ballast.",
        {
            **NAME,
            **OFF_AXIS,
            **PACKED,
            "mass_kg": Field("setComponentMass", "num", "Mass.", low=0.0, unit="kg"),
            # OpenRocket turns density into mass with the volume at the time, so it is set after the packed size.
            "density_kg_m3": Field(
                "setDensity",
                "num",
                "Density; mass comes from the packed size.",
                low=0.0,
                low_inclusive=False,
                unit="kg/m3",
                order=10,
            ),
            "mass_type": _enum(
                "setMassComponentType",
                "Label such as payload or altimeter; masscomponent counts as ballast.",
                MASS_TYPES,
                "rocketcomponent.MassComponent$MassComponentType",
            ),
        },
        frozenset({"position", "appearance", "overrides"}),
    ),
}

# Fields that describe one quantity two ways; a node sets at most one of each group.
ALTERNATIVES = (("sweep_m", "sweep_angle_deg"), ("mass_kg", "density_kg_m3"))

# Angle methods per type where OpenRocket keeps "relative" for any other choice.
RELATIVE_ANGLE_ONLY = frozenset({"launch_lug", "rail_button", "pod_set"})

# Types whose instances block may set separation_m (copies in a row along the body).
ROW_INSTANCED = frozenset({"launch_lug", "rail_button", "centering_ring", "bulkhead"})

BLOCK_DOCS = {
    "position": (
        "Where the part sits along its parent: {from: top|middle|bottom|after|tip, offset_m}. A positive offset_m "
        "moves the part aft (toward the tail) whatever it is measured from: from bottom, use 0 or a negative "
        "offset to keep a part inside its parent."
    ),
    "radial": "Distance of a booster or pod set from its parent's axis: {from: surface|surface_flush|center|coaxial, offset_m}.",
    "angle": "Rotation around the rocket's axis: {method: relative|fixed|mirror_xy, offset_deg}.",
    "instances": "Copies of the part: {count, separation_m (lugs, rail buttons, rings, bulkheads only)}.",
    "preset": 'A Parts Library preset ID loaded before the explicit fields, such as "preset-2519".',
    "appearance": 'Display colour only: {color: "#rrggbb"}.',
    "overrides": "Replace computed mass, CG or drag (needs the overrides permission): {mass_kg, cg_m, cd, children_mass, children_cg, children_cd}.",
    "motor_mount": "Make the tube a motor mount: {overhang_m, motor: {manufacturer, designation, digest}, ejection_delay_s, ignition: {event, delay_s}}.",
    "cluster": 'Cluster layout for an inner tube, such as "3-ring".',
    "points": "Freeform fin outline: [[x, y], ...] in metres, from (0, 0) along the root back to y = 0.",
    "deploy": "When a parachute or streamer opens: {event, altitude_m, delay_s}.",
    "separation": "When a stage or booster separates: {event, altitude_m, delay_s}.",
    "active": "Set false to leave the stage out of the flight.",
}

# The submission envelope.
TOP_LEVEL_KEYS = frozenset({"rocket", "declared_target_m"})
