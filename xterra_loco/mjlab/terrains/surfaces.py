"""Ground surfaces on a grass-to-marble scale, shared by terrain and randomisation.

A surface is one number ``s`` in [0, 1]: 0 is grass, 1 is dry polished marble.
Each property is blended between the two ends, and a separate wet-marble surface
sits below dry marble for grip. The ``surface_spectrum`` reset event uses these
to set each env's wheel contact; ``SurfacePatchworkTerrainCfg`` uses them to give
ground plates their own surface.

Properties, as MuJoCo contact parameters:

* ``grip``: tangential friction coefficient.
* ``torsion``: torsional friction, in metres (condim 6 contacts only).
* ``rolling``: rolling friction, in metres. Divided by the 0.086 m wheel radius it
  is the rolling-resistance coefficient: about 0.1-0.17 on grass, 0.01-0.02 on
  marble.
* ``drag``: wheel-joint friction loss in N*m, for losses in the hub and tyre.
* ``softness``: contact time constant in seconds. Larger values let the wheel sink
  further. 0.01 s is the floor at the 0.005 s physics step.
"""

from __future__ import annotations

import numpy as np

GRASS = {
    "grip": (0.55, 0.9),
    "torsion": (0.02, 0.04),
    "rolling": (0.008, 0.015),
    "drag": (0.5, 1.0),
    "softness": (0.03, 0.06),
}
"""s = 0. The grip reaches 0.9 so the evaluator's 0.8 wheel friction is covered."""

MARBLE = {
    "grip": (0.35, 0.55),
    "torsion": (0.003, 0.008),
    "rolling": (0.0008, 0.0015),
    "drag": (0.2, 0.2),
    "softness": (0.01, 0.015),
}
"""s = 1: dry polished stone or tile."""

WET_MARBLE = {**MARBLE, "grip": (0.15, 0.3)}
"""Wet or dusty marble: as hard as dry marble, with much less grip."""

PROPERTIES = tuple(GRASS)

NOMINAL = {
    "grip": 0.8,
    "torsion": 0.02,
    "rolling": 0.01,
    "drag": 0.2,
    "softness": 0.02,
}
"""The wheel contact of ``xmls/dhav1w.xml`` as the evaluator loads it: its
friction "0.8 0.02 0.01", MuJoCo's default 0.02 s solref and the 0.2 N*m joint
friction loss. It sits at the grass end of the scale (high rolling resistance)."""


def blend(s: float, u: dict[str, float]) -> dict[str, float]:
    """One surface's properties at scale position ``s``.

    ``u`` holds one draw in [0, 1] per property, which picks a value inside both
    end ranges before they are blended, so two surfaces at the same ``s`` still
    differ.
    """
    out = {}
    for name in PROPERTIES:
        lo_g, hi_g = GRASS[name]
        lo_m, hi_m = MARBLE[name]
        grass = lo_g + u[name] * (hi_g - lo_g)
        marble = lo_m + u[name] * (hi_m - lo_m)
        out[name] = (1.0 - s) * grass + s * marble
    return out


def wet(u: dict[str, float]) -> dict[str, float]:
    """One wet-marble surface."""
    return {
        name: WET_MARBLE[name][0] + u[name] * (WET_MARBLE[name][1] - WET_MARBLE[name][0])
        for name in PROPERTIES
    }


def color(s: float, is_wet: bool = False) -> tuple[float, float, float, float]:
    """Display colour: green grass through grey to white marble; wet is blue-grey."""
    if is_wet:
        return (0.62, 0.70, 0.80, 1.0)
    grass = np.array((0.30, 0.62, 0.20))
    marble = np.array((0.92, 0.91, 0.88))
    rgb = (1.0 - s) * grass + s * marble
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)



# Effective wheel/ground coefficients for the field preset. Primary traction
# measurements and the distinction from hub/rolling loss are in FIELD_ENVIRONMENT.md.
FOOTBALL_DRY = {
    "grip": (0.45, 0.80), "torsion": (0.005, 0.020),
    "rolling": (0.002, 0.006), "drag": (0.2, 0.2), "softness": (0.025, 0.045),
}
FOOTBALL_DAMP = {**FOOTBALL_DRY, "grip": (0.30, 0.60)}
DAMP_FRACTION = 0.20
