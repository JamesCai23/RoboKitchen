"""Cookware geometry, contact and thermal parameters in SI units."""

import json
from copy import deepcopy

import numpy as np

from robokitchen.data import asset_path

_DATA = json.loads((asset_path("materials/metal") / ("cookware.json")).read_text())


def spec(kind):
    """Return a mutable copy. All length and mass entries use SI units."""
    if kind not in _DATA:
        raise ValueError(f"Unknown cookware kind {kind!r}")
    return deepcopy(_DATA[kind])


def profile(kind, r, spec=None):
    """Inner floor z in metres, flat at the thickness up to the base radius.

    Radii outside the rim are clipped to rim height. Use the radius as a
    separate validity mask in field calculations. No radial model for a blade.
    """
    p = _DATA[kind] if spec is None else spec
    if kind == "spatula":
        raise ValueError("The spatula blade has no radial profile")
    inner, outer = p["base_radius_m"], p["radius_m"]
    u = np.clip((np.asarray(r, float) - inner) / (outer - inner), 0.0, 1.0)
    return p["thickness_m"] + (p["height_m"] - p["thickness_m"]) * u ** p["curve_power"]
