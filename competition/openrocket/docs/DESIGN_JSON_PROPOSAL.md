# Rocket design JSON proposal

Draft of 2026-12-05. This document specifies the JSON a model writes to describe a complete rocket, and how the environment turns it into an OpenRocket 24.12 design. It is implemented in `openrocket_env/design/` (registry, validator, builder), `openrocket_env/flight/` (live flights) and `openrocket_env/checks.py`, and the tests build every field and rule below in the real OpenRocket 24.12 app, read each value back, save and reopen the design, and fly it. Section 14 lists what is tested. Section 13 shows how the spec was checked against the OpenRocket source at tag `release-24.12`.

The spec has two parts:

- **Part 1 (sections 1–11) is the model reference.** It is written to be placed in a prompt as-is.
- **Part 2 (sections 12–15) is for the environment:** settings the brief owns, coverage, verification and open choices.

Contents:

1. [The answer](#1-the-answer)
2. [Conventions](#2-conventions)
3. [What can go inside what](#3-what-can-go-inside-what)
4. [Blocks shared by many components](#4-blocks-shared-by-many-components)
5. [Components](#5-components)
6. [Motors](#6-motors)
7. [Recovery deployment](#7-recovery-deployment)
8. [Stages](#8-stages)
9. [Rules the environment enforces](#9-rules-the-environment-enforces)
10. [Value lists](#10-value-lists)
11. [Examples](#11-examples)
12. [Settings the brief owns](#12-settings-the-brief-owns)
13. [Coverage of OpenRocket](#13-coverage-of-openrocket)
14. [Verification](#14-verification)
15. [Open choices](#15-open-choices)

Appendices: [A. Materials](#appendix-a-materials), [B. How fields map to OpenRocket](#appendix-b-how-fields-map-to-openrocket).

---

# Part 1. Model reference

## 1. The answer

Reply with one JSON object and nothing else. It has one key, `rocket`, which holds the whole design as a tree.

```json
{"rocket": {"type": "rocket", "name": "My rocket", "children": [ ...stages... ]}}
```

- Every node has a `type`. Most nodes can have `children`.
- The rocket holds stages, listed from the top (nose end) down.
- A stage holds its airframe sections (nose cone, body tubes, transitions) in order from top to bottom. They are joined end to end in that order.
- Body tubes hold everything else: fins, launch lugs, rail buttons, internal parts, recovery devices, mass components, boosters and pods.

The brief tells you the mission, the launch conditions and any limits. You do not set launch conditions in the design.

For a brief with a declared objective, add `"declared_target_m"` (metres) beside `"rocket"`; no other top-level keys are allowed.

**Read-only tools** are available while you design: `list_components`, `describe_component` (every field with unit, range, default and value labels), `list_materials`, `search_motors`, `get_motor`, `search_presets`, `get_preset` (a paste-ready node), `get_rules`, and `validate_design`, which checks a full answer against the format and the brief's static limits without flying it.

## 2. Conventions

- **Units are in the field name.** `_m` is metres, `_kg` kilograms, `_kg_m3` kilograms per cubic metre, `_s` seconds, `_deg` degrees. Fields without a suffix are plain numbers (a ratio, a count or a drag coefficient).
- **Diameters, not radii.** Every size across the rocket is a full diameter.
- **`"auto"`** is allowed where marked. The part then takes its size from its neighbour or parent, as OpenRocket's Automatic checkbox does. For example, a body tube with `"outer_diameter_m": "auto"` matches the part in front of it.
- **Value lists** (shapes, finishes, events and so on) are lowercase words from section 10.
- **Materials** are names from OpenRocket's lists (Appendix A) or the materials that ship with Parts Library presets, spelled exactly; `list_materials` serves them all. A preset material whose name is ambiguous carries its density in brackets, such as `"Balsa [40.9558 kg/m3]"`.
- **Payloads** are `mass_component` parts with `"mass_type": "payload"`, inside a hollow nose cone, body tube or transition. The brief says what mass they must carry.
- **Omitted fields** keep OpenRocket's default for that part.
- **Unknown keys are rejected.** A misspelled field is an error, not ignored.
- **`name` and `comment`** are allowed on every node. Names make errors and results easier to read. Give every part a distinct name.

## 3. What can go inside what

| Parent | Allowed children |
|---|---|
| `rocket` | `stage` |
| `stage`, `booster`, `pod_set` | `nose_cone`, `body_tube`, `transition` |
| `body_tube` | `trapezoidal_fin_set`, `elliptical_fin_set`, `freeform_fin_set`, `tube_fin_set`, `launch_lug`, `rail_button`, `booster`, `pod_set`, `inner_tube`, `tube_coupler`, `centering_ring`, `bulkhead`, `engine_block`, `parachute`, `streamer`, `shock_cord`, `mass_component` |
| `nose_cone`, `transition` | `freeform_fin_set`, `inner_tube`, `tube_coupler`, `centering_ring`, `bulkhead`, `engine_block`, `parachute`, `streamer`, `shock_cord`, `mass_component` |
| `inner_tube`, `tube_coupler` | `inner_tube`, `tube_coupler`, `centering_ring`, `bulkhead`, `engine_block`, `parachute`, `streamer`, `shock_cord`, `mass_component` |
| Every other type | Nothing |

This is OpenRocket's own nesting rule. A `booster` is a strap-on stage attached to a body tube. A `pod_set` is a set of side pods, such as nacelles, attached to a body tube.

## 4. Blocks shared by many components

### 4.1 `position`: where a part sits along its parent

```json
"position": {"from": "bottom", "offset_m": 0.0}
```

| `from` | Offset measured from |
|---|---|
| `top` | The top (front) of the parent |
| `middle` | The middle of the parent |
| `bottom` | The bottom (aft end) of the parent |
| `after` | The end of the previous sibling |
| `tip` | The tip of the rocket |

A positive offset moves the part aft. Nose cones, body tubes and transitions have no `position`: they join end to end in the order listed.

### 4.2 `radial`: how far a booster or pod set sits from its parent's axis

Only `booster` and `pod_set` accept it.

```json
"radial": {"from": "surface", "offset_m": 0.0}
```

| `from` | Meaning |
|---|---|
| `surface` | `offset_m` is measured outward from the parent's surface |
| `surface_flush` | Touching the parent's surface; the offset is ignored |
| `center` | `offset_m` is measured from the parent's axis |
| `coaxial` | On the parent's axis |

Fins always sit on the body surface and tube fins always sit around the body, so neither accepts `radial`.

### 4.3 `angle`: rotation around the rocket's axis

```json
"angle": {"method": "relative", "offset_deg": 45}
```

- **`offset_deg`** rotates the part around the axis. For fin sets and tube fins, this is what OpenRocket's editor calls "Fin rotation".
- **`method`**:
  - `relative` (the default): measured relative to the parent.
  - `fixed`: a fixed angle.
  - `mirror_xy`: mirrored across the rocket's x-y plane.
- **Who accepts what:** `launch_lug`, `rail_button` and `pod_set` accept `relative` only. Fin sets, tube fins and boosters accept all three.

### 4.4 `instances`: several copies of one part

```json
"instances": {"count": 2, "separation_m": 0.15}
```

| Component | `count` | `separation_m` |
|---|---|---|
| `launch_lug`, `rail_button`, `centering_ring`, `bulkhead` | Copies in a row along the body | Spacing between copies |
| `booster`, `pod_set` | Copies spaced evenly around the body | Not used |

For fin sets, use `fin_count`. For several motors in one mount, use `cluster` (section 6).

### 4.5 `preset`: start from a catalog part

```json
"preset": "preset-2519"
```

This loads a part from OpenRocket's Parts Library, setting its sizes and material in one step. Any fields you also give are applied afterwards and override the preset. Presets are available for:

- nose cones, body tubes, transitions and tube fins
- launch lugs and rail buttons
- inner tubes, couplers, centering rings, bulkheads and engine blocks
- parachutes and streamers

The brief lists the IDs you may use.

### 4.6 `appearance`

```json
"appearance": {"color": "#ff8800"}
```

Colour is for display only. It has no effect on the flight.

### 4.7 `overrides` (only if the brief allows it)

```json
"overrides": {"mass_kg": 0.05, "cg_m": 0.02, "cd": 0.4, "children_mass": false, "children_cg": false, "children_cd": false}
```

- **What it does:** replaces the computed mass, centre of gravity (measured from the part's front) or drag coefficient of a part.
- **`children_*`:** each flag makes the override cover the part's children as well.
- **Permission:** the brief must grant `overrides`, or the design is rejected.

## 5. Components

Lengths are in metres, angles in degrees. "auto" marks fields that accept `"auto"`.

### 5.1 `rocket`

| Field | Type | Meaning |
|---|---|---|
| `name`, `comment` | text | |
| `designer`, `revision`, `kit_name` | text | Design information |
| `design_type` | value list | `original`, `commercial_kit`, `clone_kit`, `upscale_kit`, `downscale_kit`, `modified_kit`, `kit_bash` |
| `reference_type` | value list | Length used to express stability in calibres: `nosecone`, `maximum`, `custom`. Needs the brief's `reference_length` permission |
| `custom_reference_length_m` | m | Used only with `reference_type: "custom"`. Same permission |

Blocks: `appearance`, `overrides`. Children: `stage`.

### 5.2 `stage`

Fields: `name`, `comment`. Blocks: `separation` and `active` (section 8), plus `appearance` and `overrides`. Children: airframe sections in order.

### 5.3 `booster` and `pod_set`

Fields: `name`, `comment`. Children: their own airframe sections in order.

- `booster` blocks: `instances`, `position`, `radial`, `angle`, `separation`, `active`, `appearance`, `overrides`. A booster is a stage: it can carry motors and separate.
- `pod_set` blocks: `instances`, `position`, `radial`, `angle`, `appearance`, `overrides`. Pods stay attached.

### 5.4 `nose_cone`

| Field | Type | Meaning |
|---|---|---|
| `shape` | value list | `conical`, `ogive`, `ellipsoid`, `power`, `parabolic`, `haack` |
| `shape_parameter` | number | Shape refinement; see the shape table in section 10. Set `shape` with it |
| `length_m` | m | |
| `base_diameter_m` | m, auto | Diameter at the base |
| `wall_thickness_m` | m | |
| `filled` | true/false | Solid instead of hollow |
| `flipped` | true/false | Turns the nose cone into a tail cone |
| `shoulder_length_m`, `shoulder_diameter_m`, `shoulder_thickness_m` | m | The shoulder that slides into the next tube |
| `shoulder_capped` | true/false | Closed end on the shoulder |
| `material` | bulk material | |
| `finish` | value list | Surface finish |

Blocks: `preset`, `appearance`, `overrides`. When `flipped` is true, the base and shoulder fields apply to the tail end automatically.

### 5.5 `transition`

The same as the nose cone, except:

- `fore_diameter_m` and `aft_diameter_m` (both accept auto) replace `base_diameter_m`.
- Shoulders exist at both ends: `fore_shoulder_length_m`, `fore_shoulder_diameter_m`, `fore_shoulder_thickness_m`, `fore_shoulder_capped`, and the same four with `aft_`.
- `clipped` (true/false) is available for the `ellipsoid` and `power` shapes.
- There is no `flipped`.

### 5.6 `body_tube`

| Field | Type | Meaning |
|---|---|---|
| `length_m` | m | |
| `outer_diameter_m` | m, auto | |
| `wall_thickness_m` | m | |
| `filled` | true/false | Solid |
| `material`, `finish` | | |

Blocks: `motor_mount` (section 6), `preset`, `appearance`, `overrides`.

### 5.7 Fin sets

Fields shared by `trapezoidal_fin_set`, `elliptical_fin_set` and `freeform_fin_set`:

| Field | Type | Meaning |
|---|---|---|
| `fin_count` | integer | 1 to 8 |
| `thickness_m` | m | |
| `cross_section` | value list | `square`, `rounded`, `airfoil` |
| `cant_angle_deg` | deg | −15 to 15 |
| `fillet_radius_m`, `fillet_material` | m, bulk material | Glue fillet at the root |
| `tab_height_m`, `tab_length_m` | m | Fin tab through the body wall |
| `tab_offset_m`, `tab_offset_from` | m, value list | Tab position along the root, from `top`, `middle` or `bottom` of the root |
| `material`, `finish` | | |

Blocks: `position`, `angle`, `appearance`, `overrides`. The tab fields other than height need `tab_height_m` above 0.

Fields for each shape:

- **`trapezoidal_fin_set`:**
  - `root_chord_m`, `tip_chord_m`, `height_m`.
  - Sweep as either `sweep_m` (distance the tip's leading edge sits behind the root's) or `sweep_angle_deg`, not both.
- **`elliptical_fin_set`:** `root_chord_m`, `height_m`.
- **`freeform_fin_set`:**
  - `points` is a list of `[x, y]` pairs in metres.
  - `x` runs aft along the root, starting at 0. `y` is the height above the body.
  - The first and last points must lie on the root (`y = 0`).

### 5.8 `tube_fin_set`

Fields: `fin_count` (1 to 8), `length_m`, `outer_diameter_m` (accepts auto), `wall_thickness_m`, `material`, `finish`. Blocks: `position`, `angle`, `preset`, `appearance`, `overrides`.

### 5.9 `launch_lug` and `rail_button`

- **`launch_lug`:**
  - Fields: `length_m`, `outer_diameter_m`, `wall_thickness_m`, `material`, `finish`.
  - Blocks: `position`, `angle`, `instances`, `preset`, `appearance`, `overrides`.
- **`rail_button`:**
  - Fields: `outer_diameter_m`, `inner_diameter_m`, `total_height_m`, `base_height_m`, `flange_height_m`, `screw_height_m`, `material`, `finish`.
  - The total height must be at least the base plus the flange.
  - Blocks: the same as `launch_lug`.

### 5.10 Internal structure

| Type | Fields | Blocks |
|---|---|---|
| `inner_tube` | `length_m`, `outer_diameter_m`, `wall_thickness_m`, `material`, `radial_position_m`, `radial_direction_deg`, `cluster_scale`, `cluster_rotation_deg` | `position`, `cluster`, `motor_mount`, `preset`, `appearance`, `overrides` |
| `tube_coupler` | `length_m`, `outer_diameter_m` (auto), `wall_thickness_m`, `material`, `radial_position_m`, `radial_direction_deg` | `position`, `preset`, `appearance`, `overrides` |
| `centering_ring` | `length_m`, `outer_diameter_m` (auto), `inner_diameter_m` (auto), `material`, `radial_position_m`, `radial_direction_deg` | `position`, `instances`, `preset`, `appearance`, `overrides` |
| `bulkhead` | `length_m`, `outer_diameter_m` (auto), `material`, `radial_position_m`, `radial_direction_deg` | `position`, `instances`, `preset`, `appearance`, `overrides` |
| `engine_block` | `length_m`, `outer_diameter_m` (auto), `wall_thickness_m`, `material`, `radial_position_m`, `radial_direction_deg` | `position`, `preset`, `appearance`, `overrides` |

`radial_position_m` and `radial_direction_deg` move a part off the rocket's axis, by a distance in a direction around the body.

### 5.11 Recovery and mass

Fields every one of these has:

| Field | Type | Meaning |
|---|---|---|
| `packed_length_m` | m | Length when packed |
| `packed_diameter_m` | m, auto | Diameter when packed |
| `radial_position_m`, `radial_direction_deg` | m, deg | Off-axis placement |

Fields for each type:

| Type | Fields | Blocks |
|---|---|---|
| `parachute` | `diameter_m` (canopy), `material` (surface), `line_count`, `line_length_m`, `line_material` (line), `cd` (auto) | `position`, `deploy`, `preset`, `appearance`, `overrides` |
| `streamer` | `strip_length_m`, `strip_width_m`, `material` (surface), `cd` (auto) | `position`, `deploy`, `preset`, `appearance`, `overrides` |
| `shock_cord` | `cord_length_m`, `material` (line) | `position`, `appearance`, `overrides` |
| `mass_component` | `mass_kg` or `density_kg_m3` (one of them), `mass_type` | `position`, `appearance`, `overrides` |

Some rules for these fields:

- **Drag:** for `cd`, use `"auto"` to let OpenRocket compute drag from the shape. A number needs the brief's `manual_drag` permission.
- **Mass component:** `mass_type` is a label, such as `payload` or `altimeter` (section 10). It does not change the physics, but `payload` marks the brief's payload and `masscomponent` counts as ballast.
- **Packed size of a mass component:** with `packed_diameter_m: "auto"`, OpenRocket computes the packed length itself, so give an explicit diameter if you also set `packed_length_m`.
- **Mass from density:** with `density_kg_m3`, the mass comes from the packed size.

## 6. Motors

A `body_tube` or `inner_tube` becomes a motor mount when it has a `motor_mount` block.

```json
"motor_mount": {
  "overhang_m": 0.005,
  "motor": {"manufacturer": "Estes", "designation": "C6", "digest": "c8743ef3fa99e14a89885cbe0ead47b2"},
  "ejection_delay_s": 5,
  "ignition": {"event": "automatic", "delay_s": 0.0}
}
```

| Field | Meaning |
|---|---|
| `overhang_m` | How far the motor sticks out of the aft end of the mount |
| `motor.manufacturer`, `motor.designation` | Pick a motor from the brief's motor list |
| `motor.digest` | Required when the motor has more than one thrust curve. The motor list shows the digests |
| `ejection_delay_s` | One of the delays this thrust curve is sold with, or `"plugged"` if it is sold plugged. The brief may allow any delay |
| `ignition.event` | `automatic`, `launch`, `ejection_charge`, `burnout`, `never` |
| `ignition.delay_s` | Wait after the ignition event |

What the ignition events mean:

- **`automatic`:** the bottom stage lights at launch; an upper stage lights from the ejection charge of the stage below.
- **`launch`:** lights at launch.
- **`ejection_charge`:** lights at the first ejection charge of the previous stage.
- **`burnout`:** lights at the first burnout of the previous stage.
- **`never`:** does not light.

**Clusters.** On an `inner_tube`, `"cluster": "3-ring"` turns the one tube into several identical tubes, and the same motor goes in each. The layouts are listed in section 10. `cluster_scale` sets the spacing in tube diameters (1.0 means the tubes touch), and `cluster_rotation_deg` rotates the pattern.

## 7. Recovery deployment

Parachutes and streamers deploy according to their `deploy` block.

```json
"deploy": {"event": "altitude", "altitude_m": 150, "delay_s": 0.0}
```

| `event` | Deploys at |
|---|---|
| `ejection` | The first ejection charge of this stage |
| `apogee` | Apogee |
| `altitude` | `altitude_m` during descent |
| `launch` | Launch, plus `delay_s` |
| `lower_stage_separation` | Separation of the stage below |
| `never` | Never |

`delay_s` is added after the event.

## 8. Stages

**Separation.** A stage (or booster) separates from the rest according to its `separation` block.

```json
"separation": {"event": "burnout", "delay_s": 0.1}
```

| `event` | Separates at |
|---|---|
| `burnout` | This stage's motor burnout |
| `ignition` | This stage's motor ignition |
| `ejection` | This stage's ejection charge |
| `upper_ignition` | Ignition of the stage above |
| `altitude_ascending` | `altitude_m` while climbing |
| `apogee` | Apogee |
| `altitude_descending` | `altitude_m` while falling |
| `launch` | Launch |
| `never` | Never |

**Inactive stages.** `"active": false` leaves a stage out of the flight, as when only some stages of a design are flown.

## 9. Rules the environment enforces

A design that breaks any rule below is rejected before it flies. All errors are reported together, each with its path in the JSON, for example `rocket.children[0].children[2].fin_count`.

1. **Structure:**
   - Every `type` must be listed in section 5, and every child allowed by section 3.
   - Keys must be known for that type.
   - Values must have the right type: a number, an integer, true/false, text, a value from section 10, or a material from Appendix A.
2. **One of two:**
   - Fin sweep: set `sweep_m` or `sweep_angle_deg`, not both.
   - Mass component: set `mass_kg` or `density_kg_m3`, not both.
3. **Shapes:**
   - `shape_parameter` needs a `shape` that uses one, within that shape's range (section 10).
   - `clipped` is only for `ellipsoid` and `power`.
4. **Fin tabs:** `tab_length_m`, `tab_offset_m` and `tab_offset_from` need `tab_height_m` above 0.
5. **Angles:** `launch_lug`, `rail_button` and `pod_set` accept only the `relative` angle method.
6. **Motors:**
   - The motor must be in the brief's list.
   - Give `digest` when the motor has more than one thrust curve.
   - The ejection delay must be one the curve is sold with, unless the brief allows any delay.
7. **Reference length:** `custom_reference_length_m` needs `reference_type: "custom"`.
8. **Ranges:** OpenRocket silently changes some out-of-range values instead of refusing them, so the environment checks ranges first and rejects the design.

   | Value | OpenRocket's own behaviour | Environment rule |
   |---|---|---|
   | Lengths, sizes, masses | Negative becomes 0 | Must be positive (thicknesses may be 0 only where hollow parts allow it) |
   | Wall thickness | Cut down to the radius | At most the radius |
   | `fin_count` | Forced into 1–8 | 1 to 8 |
   | `cant_angle_deg` | Forced into ±15 | −15 to 15 |
   | `cluster_scale` | Negative becomes 0 | Positive |
   | Rail button heights | Total raised to fit base and flange | Total at least base plus flange |
   | `line_count`, `cd` | Negative values accepted | `line_count` 1 or more; `cd` positive |
   | Instance counts | Below 1 ignored | 1 or more |

   The brief can tighten any range, for example a maximum total mass or a minimum length.
9. **Permissions.** Some features need the brief's permission:
   - `overrides`: the `overrides` block.
   - `custom_materials`: a material given as `{"name": ..., "density": ...}` instead of a list name.
   - `manual_drag`: a numeric `cd` on parachutes and streamers.
   - `reference_length`: `reference_type` and `custom_reference_length_m`.
   - `custom_delays`: an ejection delay the motor is not sold with.
10. **Caps:** at most 3 stages, 64 components, nesting depth 6, 8 copies per instances block and 32 freeform points, and a submission of at most 32,768 characters.
11. **Values OpenRocket changes.** After building, every field is read back from OpenRocket. If OpenRocket changed a value to fit the part's other sizes, for example a wall thicker than the radius, the design is refused with the original and changed values.
12. **Presets** must exist and match the component type. One Parts Library row with inconsistent sizes in OpenRocket itself (`preset-5179`, a coupler whose inner diameter exceeds its outer) is not offered.

## 10. Value lists

| List | Values |
|---|---|
| `shape` | `conical`, `ogive`, `ellipsoid`, `power`, `parabolic`, `haack` |
| `finish` | `rough` (500 µm), `roughunfinished` (250 µm), `unfinished` (150 µm), `normal` (regular paint, 60 µm), `smooth` (smooth paint, 20 µm), `optimum` (5 µm), `polished` (sheet metal, 2 µm), `finishpolished` (0.5 µm), `mirror` (0 µm) |
| `cross_section` | `square`, `rounded`, `airfoil` |
| `tab_offset_from` | `top`, `middle`, `bottom` |
| `mass_type` | `masscomponent`, `altimeter`, `flightcomputer`, `deploymentcharge`, `tracker`, `payload`, `recoveryhardware`, `battery` |
| `design_type` | `original`, `commercial_kit`, `clone_kit`, `upscale_kit`, `downscale_kit`, `modified_kit`, `kit_bash` |
| `reference_type` | `nosecone`, `maximum`, `custom` |
| `position.from` | `top`, `middle`, `bottom`, `after`, `tip` |
| `radial.from` | `surface`, `surface_flush`, `center`, `coaxial` |
| `angle.method` | `relative`, `fixed`, `mirror_xy` |
| `ignition.event` | `automatic`, `launch`, `ejection_charge`, `burnout`, `never` |
| `deploy.event` | `ejection`, `apogee`, `altitude`, `launch`, `lower_stage_separation`, `never` |
| `separation.event` | `burnout`, `ignition`, `ejection`, `upper_ignition`, `altitude_ascending`, `apogee`, `altitude_descending`, `launch`, `never` |
| `cluster` | `single`, `double`, `3-row`, `4-row`, `3-ring`, `4-ring`, `5-ring`, `6-ring`, `3-star`, `4-star`, `5-star`, `6-star`, `9-grid`, `9-star` |

Shape parameters, from OpenRocket's source:

| Shape | `shape_parameter` | Default | Can be clipped |
|---|---|---|---|
| `conical` | Not used | | No |
| `ogive` | 0 to 1 (1 is a tangent ogive; less is a secant ogive) | 1 | No |
| `ellipsoid` | Not used | | Yes |
| `power` | 0 to 1 (power-series exponent) | 0.5 | Yes |
| `parabolic` | 0 to 1 (1 is a full parabola, 0 is conical) | 1 | No |
| `haack` | 0 to 1/3 (0 is Von Kármán, 1/3 is LV-Haack) | 0 | No |

## 11. Examples

A single-stage rocket with one motor and a parachute:

```json
{"rocket": {"type": "rocket", "name": "Sport", "children": [
  {"type": "stage", "name": "Sustainer", "children": [
    {"type": "nose_cone", "name": "Nose", "shape": "ogive", "shape_parameter": 1.0, "length_m": 0.12,
     "base_diameter_m": 0.0416, "wall_thickness_m": 0.002, "material": "Polystyrene", "finish": "smooth",
     "shoulder_length_m": 0.03, "shoulder_diameter_m": 0.0405, "shoulder_thickness_m": 0.0015},
    {"type": "body_tube", "name": "Airframe", "length_m": 0.45, "outer_diameter_m": "auto", "wall_thickness_m": 0.0005,
     "material": "Cardboard", "finish": "normal",
     "children": [
       {"type": "inner_tube", "name": "Motor mount", "length_m": 0.08, "outer_diameter_m": 0.0195, "wall_thickness_m": 0.0005,
        "material": "Kraft phenolic", "position": {"from": "bottom", "offset_m": 0.0},
        "motor_mount": {"overhang_m": 0.005,
                        "motor": {"manufacturer": "Estes", "designation": "C6", "digest": "c8743ef3fa99e14a89885cbe0ead47b2"},
                        "ejection_delay_s": 5, "ignition": {"event": "automatic"}},
        "children": [{"type": "engine_block", "name": "Thrust ring", "length_m": 0.005, "outer_diameter_m": "auto",
                      "wall_thickness_m": 0.002, "material": "Cardboard", "position": {"from": "top", "offset_m": 0.0}}]},
       {"type": "centering_ring", "name": "Rings", "length_m": 0.003, "outer_diameter_m": "auto", "inner_diameter_m": "auto",
        "material": "Plywood (birch)", "position": {"from": "bottom", "offset_m": -0.005}, "instances": {"count": 2, "separation_m": 0.06}},
       {"type": "parachute", "name": "Chute", "diameter_m": 0.45, "cd": "auto", "material": "Ripstop nylon",
        "line_count": 6, "line_length_m": 0.4, "line_material": "Braided nylon (2 mm, 1/16 in)",
        "packed_length_m": 0.05, "packed_diameter_m": "auto", "position": {"from": "top", "offset_m": 0.05},
        "deploy": {"event": "ejection", "delay_s": 0.0}},
       {"type": "shock_cord", "name": "Cord", "cord_length_m": 1.0, "material": "Kevlar 12-strand (3.2 mm, 1/8 in)",
        "packed_length_m": 0.03, "packed_diameter_m": "auto", "position": {"from": "top", "offset_m": 0.11}},
       {"type": "trapezoidal_fin_set", "name": "Fins", "fin_count": 3, "root_chord_m": 0.07, "tip_chord_m": 0.035,
        "height_m": 0.06, "sweep_angle_deg": 30, "thickness_m": 0.003, "cross_section": "rounded",
        "material": "Basswood", "finish": "smooth", "position": {"from": "bottom", "offset_m": 0.0}},
       {"type": "launch_lug", "name": "Lug", "length_m": 0.05, "outer_diameter_m": 0.008, "wall_thickness_m": 0.0005,
        "material": "Cardboard", "position": {"from": "middle", "offset_m": 0.0}}
     ]}
  ]}
]}}
```

The C6 digest here is one of the two Estes C6 thrust curves in OpenRocket 24.12's database. It is the one sold with 0, 3, 5 and 7 s delays; the other (`743fbf9aba251dbf6b6edb163b3262c6`) is sold only plugged.

A second stage goes after the first in the rocket's `children`:

```json
{"type": "stage", "name": "Booster", "separation": {"event": "burnout", "delay_s": 0.0},
 "children": [
   {"type": "body_tube", "name": "Booster tube", "length_m": 0.12, "outer_diameter_m": "auto", "wall_thickness_m": 0.0005,
    "material": "Cardboard",
    "motor_mount": {"motor": {"manufacturer": "Estes", "designation": "C6", "digest": "c8743ef3fa99e14a89885cbe0ead47b2"},
                    "ejection_delay_s": 0, "ignition": {"event": "launch"}},
    "children": [{"type": "trapezoidal_fin_set", "name": "Booster fins", "fin_count": 3, "root_chord_m": 0.07,
                  "tip_chord_m": 0.035, "height_m": 0.06, "sweep_m": 0.03, "thickness_m": 0.003}]}
 ]}
```

For the upper stage to light from the booster, its motor uses `"ignition": {"event": "ejection_charge"}` (or `automatic`), and the booster motor's 0 s delay fires the charge at burnout.

---

# Part 2. For the environment

## 12. Settings the brief owns

The design never sets launch or simulation conditions. The brief sets them, and the environment applies them to every flight.

| Brief field (`launch.…` unless noted) | Meaning | OpenRocket call |
|---|---|---|
| `rod_length_m` | Rail or rod length | `setLaunchRodLength` |
| `rod_angle_deg` | Tilt from vertical, at most 60° | `setLaunchRodAngle` |
| `into_wind` | Point the rod into the wind | `setLaunchIntoWind` |
| `rod_direction_deg` | Rod direction; only with `into_wind: false` | `setLaunchRodDirection` |
| `site_altitude_m`, `latitude_deg`, `longitude_deg` | Launch site | `setLaunchAltitude`, `setLaunchLatitude`, `setLaunchLongitude` |
| `geodetic_method` | `flat`, `spherical` or `wgs84` | `setGeodeticComputation` |
| `temperature_k`, `pressure_pa` | Custom launch atmosphere (together); absent means the standard atmosphere | `setISAAtmosphere`, `setLaunchTemperature`, `setLaunchPressure` |
| `time_step_s`, `max_step_angle_deg`, `max_time_s` | Integrator settings | `setTimeStep`, `setMaximumStepAngle`, `setMaxSimulationTime` |
| `perfect_finish` | OpenRocket's laminar-flow skin-friction mode | `Rocket.setPerfectFinish` |
| `conditions[].wind_speed_mps`, `turbulence_intensity`, `wind_direction_deg` | One single-level wind condition | `setWindSpeedAverage`, `setWindTurbulenceIntensity`, `setWindDirection`, `setWindModelType(AVERAGE)` |
| `conditions[].wind_levels`, `wind_altitude_reference` | One multi-level wind condition: `{altitude_m, speed_mps, direction_deg, turbulence_intensity}` per level, `agl` or `msl` | `MultiLevelPinkNoiseWindModel`, `setWindModelType(MULTI_LEVEL)` |
| (environment) | Random seed, fixed for every flight | `setRandomSeed` |

The brief also carries:

- `permissions` (section 9)
- the allowed motors (with digests and delays) and presets
- the range and cap overrides
- the mission objective and limits from `METRIC_PROPOSAL.md`

**OpenRocket behaviours the environment must handle** (all confirmed in the source and in tests):

- **Wind model last.** Setting, and even reading, any single-level wind value switches OpenRocket back to the average model (`SimulationOptions.getWindSpeedAverage` and its siblings call `setWindModelType(AVERAGE)`). Apply `wind_model` after everything else, and never read single-level wind values from a multi-level run. With this order, a two-level wind of 1 then 10 m/s gave 10 m/s at apogee and 694 m of drift, and the setting survived saving.
- **Clear default wind levels.** The multi-level model starts with a default level and refuses two levels at one altitude, so clear it before adding the brief's levels.
- **Rod direction.** `launch_rod_direction_deg` is ignored while `launch_into_wind` is true; the rod follows the wind. The environment rejects a brief that sets both.
- **Not saved in `.ork`:** the random seed, the maximum step angle and perfect finish. The environment sets them on every run and records them in the result.
- **Turbulence seeds.** `PinkNoiseWindModel` takes a random seed when the simulation options are created, and `setRandomSeed` does not reach it, so gusts differed on every flight. The environment pins the average model's seed, and each wind level's, by reflection.
- **Shared motor objects.** `MassCalculation` finds a motor's burn state by object identity. When two mounts used the same motor object, a burning motor could keep its propellant mass, and two-stage flights alternated between two apogees about 10 m apart. Each mount now gets its own copy of the motor. A saved `.ork` reopened in the OpenRocket app loads shared motors again, so its replayed flights can differ.
- **Remaining variation.** Scored quantities (apogee, speeds, stability, rail exit) repeat to about one part in a million. Separated stages that tumble can still differ by a few centimetres of apogee or drift between runs.

## 13. Coverage of OpenRocket

The spec was checked against OpenRocket three ways:

1. **Every public setter** on the 21 component types, the rocket, motor, deployment, separation and flight configurations, and the simulation options: 841 setters across 27 classes, read from the running 24.12 app. Each one is a registry field, part of a block, a brief setting (`openrocket_env/design/coverage.py`), or excluded with a reason. An integration test repeats the classification by reflection.
2. **Every property the 24.12 editor binds**, read from the editor panels in `swing/.../gui/configdialog/` and the flight-configuration and simulation dialogs at tag `release-24.12`.
3. **Every element the 24.12 `.ork` loader reads**, from `DocumentConfig.java` and its handlers. Together with the editor panels, this confirms that the component menu (`ComponentAddButtons.java`) lists exactly the 21 types in section 5.

**Setters not exposed as separate fields:**

| Setter(s) | Why |
|---|---|
| `setInnerRadius` on tubes and lugs | Same as outer diameter minus wall thickness |
| `setThickness` on centering rings and bulkheads | Same as outer minus inner diameter; bulkheads are solid |
| `setArea` (parachute, streamer), `setAspectRatio` (streamer) | Same as canopy diameter, or strip length and width |
| `setFinShape` | Sets root, tip, height, sweep and thickness at once |
| `setBaseRotation` | Same as `angle.offset_deg` (the editor's "Fin rotation") |
| `setRadialShift`, `setClusterScaleAbsolute` | Same as radial position and direction, or `cluster_scale` |
| `setAftRadius`, `setForeRadius`, shoulder setters on nose cones | Covered by `base_diameter_m` and `shoulder_*`, which follow `flipped` |
| `setClipped` on nose cones | A no-op in OpenRocket |
| `setRadiusMethod`, `setRadiusOffset` on fin sets and tube fins | OpenRocket forces fins onto the surface and tube fins onto the axis |
| `setAngleMethod` other than relative on lugs, rail buttons, pods | OpenRocket keeps relative |
| `setInstanceCount` on other components | Not instanced; on fin sets it is the fin count; on inner tubes it throws and points to clusters |
| `setAxialMethod`, `setAxialOffset` on nose cones, body tubes, transitions | OpenRocket honours only "after" and "tip" for them, and "tip" lets sections overlap; the editor has no placement control for them |
| `setID`, `setBypassChangeEvent`, `setIgnorePresetClearing`, `setDisplayOrder_*`, `setInsideColorComponentHandler`, `setDocument`, `setFlightConfiguration`, `setSelectedConfiguration`, `setStageNumber`, `setVisible`, `setLineStyle` | Internal bookkeeping, editor display or 2D drawing |
| `FlightConfiguration.setName` | The environment builds one flight configuration |
| `setAppearance` beyond colour | Decals and textures need image files and do not affect flight |

**OpenRocket features left out:**

| Feature | Why |
|---|---|
| Simulation extensions (Air Start, Roll Control, Damping Moment, CSV Save, Print Simulation, Stop Simulation, JavaScript and Java code) | They run code or change the launch itself. Air Start could become a brief option later |
| Importing custom motor files | The brief supplies the motor list from OpenRocket's built-in database (1,088 motor sets from 28 manufacturers; 333 sets have more than one thrust curve) |
| Several flight configurations per design | One design flies one configuration; the brief varies conditions instead |
| Parachute spill hole | Not available in 24.12: its editor control is commented out ("TODO COMPLETE Spill hole development") and `Parachute` has no setter |
| Rocket "optimised for" flags | Commented out of the 24.12 editor, and not present in the installed 24.12 build |
| The legacy `Sleeve` component | Not in the component menu or the `.ork` loader |

## 14. Verification

The implementation is tested against the installed OpenRocket 24.12 app ([integration tests](../tests/integration/)) and without it ([unit tests](../tests/unit/)).

| Test | Result |
|---|---|
| Every field set on its own, read back live, then saved to `.ork`, reopened and read again | 227 of 227 pass, including all 16 `"auto"` cases |
| Every value of every value list and block word set and read back | All pass (129 field values plus position, radial, angle and cluster words) |
| One design using every component type and block: two stages, strap-on boosters, side pods, a three-motor cluster, every recovery type, a custom material and overrides | Built, flown in two conditions with three separate flight paths each, saved, and reopened with motors and materials intact |
| Every Parts Library preset loaded in OpenRocket and read back | Matches the node the catalog serves, for all 8,219 offered (component, preset) pairs |
| Setter coverage | 841 public setters classified, none unaccounted for |
| Refusals | 25 kinds of bad design refused before building, each with its JSON path; values OpenRocket would change refused after building |
| Repeat flights in gusty wind | Scored quantities equal to one part in a million |
| Brief format | 25 tier 1 briefs valid; every allowed motor exists in OpenRocket's database; every brief renders a prompt |
| Checks and score | Each breach fails exactly its checks; Quality, band and declared objectives, and the training-reward ordering hold |
| Witnesses | WITNESS_SUMMARY |

Building and testing found these OpenRocket behaviours, now rules or workarounds:

- fin rotation and fin angle offset are one property
- fins cannot leave the body surface; tube fins cannot leave the axis
- nose cones cannot be clipped
- perfect finish, the random seed and the maximum step angle are not saved
- tab sizes are not saved without a tab height
- the wind model resets as described in section 12
- each thrust curve has its own delays
- turbulence seeds and shared motor objects made flights irreproducible (section 12)
- a mass component's automatic packed diameter recomputes its packed length
- one Parts Library preset has inconsistent sizes

## 15. Open choices

1. **Caps.** Implemented defaults: at most 3 stages, 64 components, nesting depth 6, 8 copies per instances block. These are our choices, sized for briefs up to high-power single-stage rockets; briefs cannot yet override them.
2. **Default ranges** beyond OpenRocket's own limits, such as minimum wall and fin thickness (section 8 of `METRIC_PROPOSAL.md`). These are set per brief, with global defaults.
3. **Default permissions.** Proposed: all off. `custom_delays` on only for briefs that model adjustable motors.
4. **Presets.** Keep them as a shorthand, as above, or require explicit numbers.
5. **Air Start** as a brief option for advanced briefs.

---

## Appendix A. Materials

Names as OpenRocket 24.12 lists them, with density in brackets. Parts Library presets add about 1,200 more materials, served by `list_materials`.

**Bulk materials** (structures; kg/m³):

ABS - 100% infill (1050) · Acrylic (1190) · Aluminum (2700) · Balsa (170) · Basswood (500) · Birch (670) · Blue tube (1300) · Brass (8600) · Carbon fiber (1780) · Cardboard (680) · Cork (240) · Delrin (1420) · Depron (XPS) (40) · Fiberglass (1850) · Kraft phenolic (950) · Maple (755) · Nylon (1150) · PETG - 100% infill (1250) · PLA - 100% infill (1250) · PVC (1390) · Paper (office) (820) · Pine (530) · Plywood (birch) (630) · Polycarbonate (Lexan) (1200) · Polystyrene (1050) · Quantum tubing (1050) · Spruce (450) · Steel (7850) · Styrofoam "Blue foam" (XPS) (32) · Styrofoam (generic EPS) (20) · Titanium (4500)

**Surface materials** (parachutes and streamers; kg/m²):

Cellophane (0.018) · Crêpe paper (0.025) · Mylar (0.021) · Paper (office) (0.08) · Polyethylene (heavy) (0.04) · Polyethylene (thin) (0.015) · Ripstop nylon (0.067) · Silk (0.06)

**Line materials** (shroud lines and shock cords; kg/m):

Braided nylon (2 mm, 1/16 in) (0.001) · Braided nylon (3 mm, 1/8 in) (0.0035) · Elastic braided cord (flat 10 mm, 3/8 in) (0.00381) · Elastic braided cord (flat 13 mm, 1/2 in) (0.00551172) · Elastic braided cord (flat 3.2 mm, 1/8 in) (0.00106) · Elastic braided cord (flat 4 mm, 5/32 in) (0.002) · Elastic braided cord (flat 6.4 mm, 1/4 in) (0.00254) · Elastic braided cord (round 2 mm, 1/16 in) (0.0035) · Elastic braided cord (round 2.5 mm, 3/32 in) (0.0038) · Elastic cord (flat 12 mm, 1/2 in) (0.008) · Elastic cord (flat 19 mm, 3/4 in) (0.0012) · Elastic cord (flat 25 mm, 1 in) (0.0016) · Elastic cord (flat 6 mm, 1/4 in) (0.0043) · Elastic cord (round 2 mm, 1/16 in) (0.0018) · Elastic rubber band (flat 3.2 mm, 1/8 in) (0.00297638) · Elastic rubber band (flat 6.4 mm, 1/4 in) (0.00613107) · Kevlar 12-strand (10 mm, 3/8 in) (0.0595265) · Kevlar 12-strand (11 mm, 7/16 in) (0.0744082) · Kevlar 12-strand (13 mm, 1/2 in) (0.116077) · Kevlar 12-strand (14 mm, 9/16 in) (0.208343) · Kevlar 12-strand (16 mm, 5/8 in) (0.287216) · Kevlar 12-strand (19 mm, 3/4 in) (0.349718) · Kevlar 12-strand (25 mm, 1 in) (0.456866) · Kevlar 12-strand (3.2 mm, 1/8 in) (0.00967306) · Kevlar 12-strand (4.8 mm, 3/16 in) (0.017858) · Kevlar 12-strand (6.4 mm, 1/4 in) (0.0297633) · Kevlar 12-strand (7.9 mm, 5/16 in) (0.0446449) · Kevlar thread 138  (0.4 mm, 1/64 in) (0.00014808) · Kevlar thread 207  (0.5 mm, 1/64 in) (0.00023622) · Kevlar thread 346  (0.7 mm, 1/32 in) (0.00047243) · Kevlar thread 415  (0.8 mm, 1/32 in) (0.00055117) · Kevlar thread 800 (1.1 mm, 3/64 in) (0.00099211) · Nylon flat webbing lg. (14 mm, 9/16 in) (0.027231) · Nylon flat webbing lg. (25 mm, 1 in) (0.0396982) · Nylon flat webbing md. (10 mm, 3/8 in) (0.00951444) · Nylon flat webbing md. (13 mm, 1/2  in) (0.0133421) · Nylon flat webbing md. (16 mm, 5/8 in) (0.0161855) · Paraline small IIIA (6.4 mm, 1.4 in) (0.00371829) · Thread (heavy-duty) (0.0003) · Tubular nylon (11 mm, 7/16 in) (0.013) · Tubular nylon (14 mm, 9/16 in) (0.016) · Tubular nylon (25 mm, 1 in) (0.029)

Write each name exactly as shown, without the density. Some names contain two spaces, such as `"Kevlar thread 138  (0.4 mm, 1/64 in)"` and `"Nylon flat webbing md. (13 mm, 1/2  in)"`.

## Appendix B. How fields map to OpenRocket

The environment applies each field with exactly one OpenRocket setter, after converting units: diameters are halved into OpenRocket's radii, and degrees become radians.

- **Naming.** Most fields map to the setter of the same name: `length_m` → `setLength`, `wall_thickness_m` → `setThickness`, `fin_count` → `setFinCount`. `"auto"` maps to the matching `set…Automatic(true)`.
- **Exceptions:**
  - `base_diameter_m` → `NoseCone.setBaseRadius`.
  - `shoulder_*` → `NoseCone.setShoulder*`.
  - `root_chord_m` on elliptical fins → `setLength`.
  - `packed_length_m` and `packed_diameter_m` → `setLength` and `setRadius` on recovery and mass parts.
  - `mass_kg` → `setComponentMass`.
  - `mass_type` → `setMassComponentType`.
  - `cd` → `setCD`, or `setCDAutomatic`.
- **Blocks:**
  - `position` → `setAxialMethod`, then `setAxialOffset`.
  - `radial` → `setRadiusMethod`, then `setRadiusOffset`.
  - `angle` → `setAngleMethod`, then `setAngleOffset`.
  - `instances` → `setInstanceCount`, `setInstanceSeparation`.
  - `cluster` → `InnerTube.setClusterConfiguration`.
  - `points` → `FreeformFinSet.setPoints`.
  - `deploy` → the parachute's or streamer's `DeploymentConfiguration`.
  - `separation` → the stage's `StageSeparationConfiguration`.
  - `motor_mount` → `setMotorMount`, `setMotorOverhang`, and a `MotorConfiguration` with `setMotor`, `setEjectionDelay`, `setIgnitionEvent` and `setIgnitionDelay`.
  - `active: false` → `FlightConfiguration.clearStage`.
- **Order matters in a few places, and the builder applies fields in this order:**
  - `shape` before `shape_parameter` and `clipped`. Setting the shape resets both.
  - `flipped` before the base and shoulder fields.
  - Each block's method before its offset.
  - Presets before explicit fields.
  - In the brief, `wind_model` last.
