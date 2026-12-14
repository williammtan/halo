"""Constants for the 3D rocket model that the viewer shows.

The site build hashes this file to key its model cache, so keep only model settings here.
"""

# The Sculta CAD tool that meshes the 3D model, pinned to the version the model builder was written for.
SCULTA_PACKAGE = "sculta-3d@0.4.6"
# Time limit for one model, and for the check that runs once per build. The check also downloads the package,
# so it gets the longer limit.
SCULTA_TIMEOUT_S = 120
SCULTA_FIRST_TIMEOUT_S = 600
# Time to collect the last output after Sculta is stopped.
SCULTA_STOP_TIMEOUT_S = 10
# Facets around round parts, and radius samples along a nose cone or transition.
MODEL_SEGMENTS = 48
MODEL_REVOLVE_SAMPLES = 40
# Facets around a rail button, which is small enough that fewer facets look the same.
MODEL_BUTTON_SEGMENTS = 16
MM_PER_M = 1000.0
# The inner cut runs past both ends of a hollow part, so the cut leaves no skin over the open ends.
CUT_OVERRUN_MM = 0.5
# Parts thinner than this cannot be meshed, so they are left out.
MIN_SIZE_MM = 0.05
SHELL_KINDS = frozenset({"NoseCone", "BodyTube", "Transition"})
TUBE_KINDS = frozenset({"InnerTube", "CenteringRing", "EngineBlock", "Bulkhead", "TubeCoupler", "LaunchLug"})
MASS_KINDS = frozenset({"MassComponent", "Parachute", "ShockCord", "Streamer"})
# Assemblies hold other parts and have no shape of their own. Any other kind with no shape is reported as left out.
UNDRAWN_KINDS = frozenset({"Rocket", "AxialStage", "ParallelStage", "PodSet"})
# sRGB colours (0 to 1) per OpenRocket component class.
MODEL_COLORS = {
    "NoseCone": (0.75, 0.12, 0.08),
    "BodyTube": (0.86, 0.87, 0.89),
    "Transition": (0.86, 0.87, 0.89),
    "TrapezoidFinSet": (0.08, 0.2, 0.55),
    "EllipticalFinSet": (0.08, 0.2, 0.55),
    "FreeformFinSet": (0.08, 0.2, 0.55),
    "InnerTube": (0.62, 0.45, 0.25),
    "TubeCoupler": (0.62, 0.45, 0.25),
    "CenteringRing": (0.5, 0.33, 0.16),
    "Bulkhead": (0.5, 0.33, 0.16),
    "EngineBlock": (0.5, 0.33, 0.16),
    "Motor": (0.12, 0.12, 0.13),
    "Parachute": (0.95, 0.45, 0.05),
    "Streamer": (0.95, 0.45, 0.05),
    "ShockCord": (0.9, 0.78, 0.1),
    "MassComponent": (0.35, 0.36, 0.38),
    "LaunchLug": (0.2, 0.2, 0.22),
    "RailButton": (0.2, 0.2, 0.22),
    "default": (0.5, 0.5, 0.5),
}
