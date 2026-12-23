"""Read registered multiview specimens; preserve the existing slice definition."""

import manifold3d as m
import numpy as np
from pxr import Usd, UsdGeom

from robokitchen.behaviors.cooking.portion import HotSurface, Portion
from robokitchen.data import asset_path
from robokitchen.materials import metal
from robokitchen.materials.food import food
from robokitchen.solvers.thermal.metal import Pan
from robokitchen.solvers.thermal.volume import Volume

ROOT = asset_path("assets")


def sample(kind, initial_C=22.0, hold_s=0.0):
    if hold_s < 0 or not np.isfinite(hold_s):
        raise ValueError("Invalid closed conditioning time")
    source = food(kind)
    with np.load(ROOT / kind / "volume" / f"{kind}_cut.npz") as f:
        up, half = f["normal"], float(f["half_m"])
    with np.load(ROOT / kind / "volume" / f"{kind}.npz") as f:
        ijk = f["ijk"]
        x = f["xyz_m"]
        labels = f["regions"][f["label"]]
        pitch = float(f["pitch_m"])
        mass, params, law = source.bind(labels, float(f["mass_kg"]))
    keep = (x @ up >= -half) & (x @ up < half)
    volume = Volume(
        ijk[keep], pitch, mass[keep], {k: a[keep] for k, a in params.items()}, initial_C
    )
    # Isothermal sealed preconditioning, no evaporation or temperature gradients.
    volume._react(hold_s)
    stage = Usd.Stage.Open(str(ROOT / kind / "model.usdc"))
    prim = UsdGeom.Mesh(stage.GetPrimAtPath("/Ingredient/Body"))
    points = np.array(prim.GetPointsAttr().Get(), dtype=float)
    faces = np.asarray(prim.GetFaceVertexIndicesAttr().Get(), dtype=np.uint64).reshape(
        -1, 3
    )
    mesh = m.Manifold(m.Mesh64(points.copy(), faces.copy()))
    mesh = mesh.trim_by_plane(up, -half).trim_by_plane(-up, -half)
    if mesh.status() != m.Error.NoError or mesh.volume() <= 0:
        raise ValueError("Invalid specimen exterior")
    if np.allclose(up, [0, 1, 0]):
        x = np.c_[x[:, 0], -x[:, 2], x[:, 1]]
        mesh = mesh.rotate((90, 0, 0))
    elif not np.allclose(up, [0, 0, 1]):
        raise ValueError("Unsupported acquisition frame")
    return Portion(
        kind, mesh, x[keep], labels[keep], {k: v[keep] for k, v in law.items()}, volume
    )


def skillet(initial_C=155.0):
    pan = Pan(metal.spec("skillet"), lambda r: metal.profile("skillet", r), 39)
    pan.T[:] = initial_C
    return HotSurface(pan)
