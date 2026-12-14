"""Render a competition brief as the prompt the model reads."""

from __future__ import annotations

from openrocket_env.briefs.schema import Brief
from openrocket_env.constants.briefs import FEET_TO_M, QUALITY_ZERO_FRACTION

FORMAT_GUIDE = (
    'Reply with one JSON object: {"rocket": {...}} describing the complete rocket as a tree, '
    '"type" on every node. The rocket holds stages (top first); a stage holds nose cones, body tubes and '
    "transitions in order; body tubes hold fins, launch guides, internal parts, recovery devices, mass "
    "components, boosters and pods. Field names end in their unit (_m, _kg, _s, _deg); sizes are diameters. "
    'Payloads are mass_component parts with "mass_type": "payload". Motors go in a "motor_mount" block on a '
    "body tube or inner tube, naming the motor's manufacturer, designation and the thrust-curve digest "
    "search_motors shows, and an ejection delay that curve is sold with."
)
BUDGET_GUIDE = (
    "The whole conversation, tool replies included, has a fixed token budget, and an episode that runs out "
    "before submitting scores zero. Use focused lookups (filter search_motors by class, diameter, impulse or "
    "thrust), check your design with validate_design, then submit it by calling submit_design with the whole "
    "JSON object. submit_design ends the conversation; call it once."
)
# A complete, valid single-stage design (an Estes C6 sport rocket) to show the shape of an answer.
EXAMPLE_DESIGN = '{"rocket":{"type":"rocket","name":"Sport","children":[{"type":"stage","name":"Sustainer","children":[{"type":"nose_cone","name":"Nose","shape":"ogive","shape_parameter":1.0,"length_m":0.12,"base_diameter_m":0.0416,"wall_thickness_m":0.002,"material":"Polystyrene","finish":"smooth","shoulder_length_m":0.03,"shoulder_diameter_m":0.0405,"shoulder_thickness_m":0.0015},{"type":"body_tube","name":"Airframe","length_m":0.45,"outer_diameter_m":"auto","wall_thickness_m":0.0005,"material":"Cardboard","finish":"normal","children":[{"type":"inner_tube","name":"Motor mount","length_m":0.08,"outer_diameter_m":0.0195,"wall_thickness_m":0.0005,"material":"Kraft phenolic","position":{"from":"bottom","offset_m":0.0},"motor_mount":{"overhang_m":0.005,"motor":{"manufacturer":"Estes","designation":"C6","digest":"c8743ef3"},"ejection_delay_s":5,"ignition":{"event":"automatic"}},"children":[{"type":"engine_block","name":"Thrust ring","length_m":0.005,"outer_diameter_m":"auto","wall_thickness_m":0.002,"material":"Cardboard","position":{"from":"top","offset_m":0.0}}]},{"type":"centering_ring","name":"Rings","length_m":0.003,"outer_diameter_m":"auto","inner_diameter_m":"auto","material":"Plywood (birch)","position":{"from":"bottom","offset_m":-0.005},"instances":{"count":2,"separation_m":0.06}},{"type":"parachute","name":"Chute","diameter_m":0.45,"cd":"auto","material":"Ripstop nylon","line_count":6,"line_length_m":0.4,"line_material":"Braided nylon (2 mm, 1/16 in)","packed_length_m":0.05,"packed_diameter_m":"auto","position":{"from":"top","offset_m":0.05},"deploy":{"event":"ejection","delay_s":0.0}},{"type":"shock_cord","name":"Cord","cord_length_m":1.0,"material":"Kevlar 12-strand (3.2 mm, 1/8 in)","packed_length_m":0.03,"packed_diameter_m":"auto","position":{"from":"top","offset_m":0.11}},{"type":"trapezoidal_fin_set","name":"Fins","fin_count":3,"root_chord_m":0.07,"tip_chord_m":0.035,"height_m":0.06,"sweep_angle_deg":30,"thickness_m":0.003,"cross_section":"rounded","material":"Basswood","finish":"smooth","position":{"from":"bottom","offset_m":0.0}},{"type":"launch_lug","name":"Lug","length_m":0.05,"outer_diameter_m":0.008,"wall_thickness_m":0.0005,"material":"Cardboard","position":{"from":"middle","offset_m":0.0}}]}]}]}}'


def _altitude(metres: float, units: str) -> str:
    """Show an altitude in the brief's units, with metres when the brief uses feet.

    Args:
        metres: Altitude in metres.
        units: "ft" or "m".

    Returns:
        Text such as "800 ft (243.8 m)".
    """
    if units == "ft":
        return f"{metres / FEET_TO_M:,.0f} ft ({metres:,.1f} m)"
    return f"{metres:,.1f} m"


def _objective(brief: Brief) -> str:
    """Describe the altitude objective.

    Args:
        brief: The brief.

    Returns:
        One or two sentences.
    """
    objective, units = brief["objective"], brief["units_shown"]
    kind = objective["kind"]
    if kind == "point":
        return f"Target peak altitude: {_altitude(objective['target_m'], units)}."
    if kind == "drawn":
        return (
            f"Target peak altitude (drawn on the day between {_altitude(objective['draw_min_m'], units)} and "
            f"{_altitude(objective['draw_max_m'], units)}): {_altitude(objective['target_m'], units)}."
        )
    if kind == "band":
        return (
            f"Target peak altitude: {_altitude(objective['target_m'], units)}. Flights outside "
            f"{_altitude(objective['min_m'], units)} to {_altitude(objective['max_m'], units)} score zero."
        )
    return (
        f"Declare your own target peak altitude between {_altitude(objective['min_m'], units)} and "
        f"{_altitude(objective['max_m'], units)} and give it in metres as top-level declared_target_m. "
        "You are scored against your declaration."
    )


def _limits(brief: Brief) -> list[str]:
    """List the brief's design and flight limits as short lines.

    Args:
        brief: The brief.

    Returns:
        Bulleted lines.
    """
    lines = []
    payload = brief["payload"]
    if payload is not None:
        rule = "exactly" if payload["mass_rule"] == "exact" else "at least"
        lines.append(
            f"Payload: {payload['description']} ({payload['count']} x {payload['mass_kg'] * 1000:.4g} g, {rule} "
            f"{payload['count'] * payload['mass_kg'] * 1000:.4g} g in total), enclosed in the airframe."
        )
        if "min_container_diameter_m" in payload:
            lines.append(
                f"Payload container inside diameter: at least {payload['min_container_diameter_m'] * 1000:.4g} mm."
            )
    m = brief["motors"]
    motor_bits = [f"at most {m['max_stages']} stage(s)"]
    if "max_class" in m:
        motor_bits.append(f"class {m['max_class']} or lower")
    if "max_total_impulse_ns" in m:
        motor_bits.append(f"total impulse at most {m['max_total_impulse_ns']:.4g} N·s")
    if "max_motor_impulse_ns" in m:
        motor_bits.append(f"each motor at most {m['max_motor_impulse_ns']:.4g} N·s")
    if "max_motors" in m:
        motor_bits.append(f"at most {m['max_motors']} motor(s)")
    if "diameter_m" in m:
        motor_bits.append(f"{m['diameter_m'] * 1000:.4g} mm motors")
    if "allowed" in m:
        motor_bits.append("only " + ", ".join(f"{a['manufacturer']} {a['designation']}" for a in m["allowed"]))
    motor_bits.append("boosters allowed" if m["boosters_allowed"] else "no boosters")
    if m["all_ignite_at_launch"]:
        motor_bits.append("all motors light at launch")
    lines.append("Motors: " + "; ".join(motor_bits) + ".")
    a = brief["airframe"]
    airframe_bits = []
    if "max_liftoff_mass_kg" in a:
        airframe_bits.append(f"liftoff mass at most {a['max_liftoff_mass_kg'] * 1000:.4g} g")
    if "min_liftoff_mass_kg" in a:
        airframe_bits.append(f"liftoff mass at least {a['min_liftoff_mass_kg'] * 1000:.4g} g")
    if "min_length_m" in a:
        airframe_bits.append(f"length at least {a['min_length_m'] * 1000:.4g} mm")
    if "max_length_m" in a:
        airframe_bits.append(f"length at most {a['max_length_m'] * 1000:.4g} mm")
    if "min_body_diameter_m" in a:
        airframe_bits.append(f"body tubes at least {a['min_body_diameter_m'] * 1000:.4g} mm across")
    if "min_length_to_diameter" in a:
        airframe_bits.append(f"length at least {a['min_length_to_diameter']:.4g} body diameters")
    if "max_ballast_fraction" in a:
        airframe_bits.append(f"ballast at most {a['max_ballast_fraction']:.0%} of the rest of the rocket")
    if "two_diameters" in a:
        t = a["two_diameters"]
        airframe_bits.append(
            f"one body tube at least {t['min_large_diameter_m'] * 1000:.4g} mm across and {t['min_large_length_m'] * 1000:.4g} mm "
            f"long, and another whose diameter differs by at least {t['min_difference_m'] * 1000:.4g} mm"
        )
    if airframe_bits:
        lines.append("Airframe: " + "; ".join(airframe_bits) + ".")
    r = brief["recovery"]
    recovery = {
        "parachute": "parachute recovery",
        "parachute_or_streamer": "parachute or streamer recovery",
        "any": "any recovery device",
    }
    recovery_bits = [recovery[r["device"]]]
    if r["every_section_recovered"]:
        recovery_bits.append("every stage carries its own recovery device")
    if "dual_deploy" in r:
        d = r["dual_deploy"]
        if "drogue_min_mps" in d or "drogue_max_mps" in d:
            recovery_bits.append(
                f"drogue descent {d.get('drogue_min_mps', 0):.4g} to {d.get('drogue_max_mps', float('inf')):.4g} m/s"
            )
        if "main_max_altitude_m" in d:
            recovery_bits.append(f"main parachute opens at or below {d['main_max_altitude_m']:.4g} m")
        if "main_min_altitude_m" in d:
            recovery_bits.append(f"main parachute opens at or above {d['main_min_altitude_m']:.4g} m")
    lines.append("Recovery: " + "; ".join(recovery_bits) + ".")
    s = brief["safety"]
    st = s["stability"]
    unit = "calibers" if st["basis"] == "calibers" else "% of rocket length"
    safety_bits = [f"stability at least {st['min']:.4g} {unit} from rail exit to burnout"]
    if "max" in st:
        safety_bits.append(f"stability at most {st['max']:.4g} {unit}")
    if "max_at_rail_exit" in st:
        safety_bits.append(f"at most {st['max_at_rail_exit']:.4g} {unit} at rail exit")
    for key, text in (
        ("min_rail_exit_mps", "rail exit speed at least {:.4g} m/s"),
        ("min_thrust_to_weight", "thrust-to-weight at least {:.4g}"),
        ("max_mach", "top speed below Mach {:.4g}"),
        ("max_landing_speed_mps", "landing speed at most {:.4g} m/s for every part"),
        ("max_landing_energy_j", "landing energy at most {:.4g} J for every part"),
        ("max_descent_time_s", "apogee to landing at most {:.4g} s"),
        ("max_drift_m", "drift at most {:.4g} m"),
        ("max_apogee_m", "peak altitude at most {:.4g} m"),
    ):
        if key in s:
            safety_bits.append(text.format(float(s[key])))
    lines.append("Safety: " + "; ".join(safety_bits) + ".")
    return [f"- {line}" for line in lines]


def _launch(brief: Brief) -> str:
    """Describe the launch conditions.

    Args:
        brief: The brief.

    Returns:
        One paragraph.
    """
    launch = brief["launch"]
    winds = ", ".join(f"{c['wind_speed_mps']:.4g}" for c in launch["conditions"])
    tilt = "vertical" if launch["rod_angle_deg"] == 0 else f"tilted {launch['rod_angle_deg']:.4g} degrees"
    return (
        f"Launch: {launch['rod_length_m']:.4g} m rail or rod, {tilt}, site altitude {launch['site_altitude_m']:.4g} m. "
        f"The design is flown once in each wind condition ({winds} m/s); every flight must pass every limit."
    )


def _outside(brief: Brief) -> list[str]:
    """List the parts of the rule book's mission this brief does not check or score.

    Args:
        brief: The brief.

    Returns:
        One section, or none when nothing is left out.
    """
    left_out = brief.get("not_modelled") or []
    if not left_out:
        return []
    return [
        "Outside this brief (described above but not checked or scored):\n"
        + "\n".join(f"- {item}" for item in left_out)
    ]


def render_prompt(brief: Brief) -> str:
    """Render a brief as the full prompt.

    Args:
        brief: The brief.

    Returns:
        The prompt text.
    """
    sections = [
        f"{brief['title']} (brief_id: {brief['brief_id']})",
        brief["mission"],
        *_outside(brief),
        _objective(brief),
        "Limits:\n" + "\n".join(_limits(brief)),
        _launch(brief),
        (
            "Scoring: any broken limit scores 0. Otherwise each flight scores 1 on target, falling in a straight "
            f"line to 0 at {QUALITY_ZERO_FRACTION:.0%} off; the score is the average over the wind conditions."
        ),
        FORMAT_GUIDE,
        "Example of a complete answer for a different, small rocket (adapt everything to this brief):\n"
        + EXAMPLE_DESIGN,
        BUDGET_GUIDE,
    ]
    return "\n\n".join(sections)
