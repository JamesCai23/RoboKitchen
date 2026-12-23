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
    spec = cookware.spec(tool)
    spec.update(
        mass_kg=grab(obj, "physics:mass"),
        heat_capacity_JkgK=grab(obj, "thermal:specificHeatJkgK"),
        emissivity=grab(obj, "thermal:emissivity"),
        conductivity_WmK=grab(obj, "thermal:conductivityWmK"),
    )
    pan = Pan(spec, lambda r: cookware.profile(tool, r), n=39)
    origin = room.sites[0] + [0, 0, 0.024]
    return pan, origin
