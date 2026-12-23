"""Bind the actual authored cookware mass and thermal properties at reset."""

import numpy as np
from pxr import UsdGeom as G

from robokitchen.behaviors.appliances.stove import grab, prim
from robokitchen.data import asset_path
from robokitchen.materials import metal as cookware
from robokitchen.solvers.thermal.metal import Pan

ASSET = asset_path("scenes/kitchen_01/scene.usda")


def pose(stage, key):
    mat = G.Xformable(prim(stage, key)).ComputeLocalToWorldTransform(0)
    return np.array(mat.ExtractTranslation()), np.array(mat.ExtractRotationMatrix()).T


def pan_surface(world, tool):
    if tool not in ("skillet", "wok"):
        raise ValueError("Unsupported pan")
    room = world.room
    obj = prim(world.stage, tool)
    spec = bound_spec(obj, tool)
    spec["induction"] = room.induction
    pan = Pan(spec, lambda r: cookware.profile(tool, r, spec), n=39)
    origin = room.sites[0] + [0, 0, 0.024]
    return pan, origin


def bound_spec(obj, tool):
    """Use the SI dimensions bound to this vessel, including scaled variants."""
    spec = cookware.spec(tool)
    spec.update(
        mass_kg=grab(obj, "physics:mass"),
        heat_capacity_JkgK=grab(obj, "thermal:specificHeatJkgK"),
        emissivity=grab(obj, "thermal:emissivity"),
        conductivity_WmK=grab(obj, "thermal:conductivityWmK"),
    )
    scale = obj.GetAttribute("thermal:geometryScale").Get()
    if scale is not None:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid vessel scale")
        for key in ("radius_m", "base_radius_m", "height_m", "thickness_m"):
            spec[key] *= scale
    radius = obj.GetAttribute("thermal:radiusM").Get()
    if radius is not None:
        height = grab(obj, "thermal:wallHeightM")
        if not (0.01 < radius < 1 and 0.004 < height < 1):
            raise ValueError("Invalid cylindrical pot dimensions")
        spec.update(
            radius_m=radius,
            base_radius_m=radius - 0.007,
            height_m=height,
            thickness_m=0.004,
            curve_power=1.8,
        )
    return spec
