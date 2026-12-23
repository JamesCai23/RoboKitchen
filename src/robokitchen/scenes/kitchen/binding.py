"""Read authored thermal properties once and drive heat exchange from measured PhysX poses."""

import json
from pathlib import Path

from pxr import Usd
from pxr import UsdGeom as G

from robokitchen.data import asset_path
from robokitchen.solvers.atmosphere.field import compile_grid

HERE = asset_path("scenes/kitchen_01")


def compile_stage(stage, config=None):
    cfg = config
    if cfg is None:
        root = stage.GetRootLayer().realPath
        sidecar = (Path(root).parent if root else HERE) / "kitchen.json"
        if not sidecar.is_file():
            sidecar = HERE / "kitchen.json"
        cfg = json.loads(sidecar.read_text())
    if G.GetStageMetersPerUnit(stage) != 1 or G.GetStageUpAxis(stage) != "Z":
        raise ValueError("Require a normalized SI Z-up root layer")
    cache = G.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])

    def prim(k):
        p = stage.GetPrimAtPath("/World/" + k)
        if not p:
            raise ValueError("Missing asset " + k)
        return p

    def bound(k):
        b = cache.ComputeWorldBound(prim(k)).ComputeAlignedRange()
        return list(b.GetMin()) + list(b.GetMax())

    boxes = {k: bound(k) for k in cfg["box_prims"]}
    grid = compile_grid(
        cfg, [*boxes.values(), *cfg["extra_boxes_m"]], boxes[cfg["hood"]]
    )
    asset = prim(cfg["range"])
    sheet = prim(cfg["receiver"])

    def read(p, k):
        return float(p.GetAttribute("thermal:" + k).Get())

    sites = [
        list(
            G.Xformable(stage.GetPrimAtPath(p))
            .ComputeLocalToWorldTransform(0)
            .ExtractTranslation()
        )
        for p in asset.GetRelationship("thermal:sites").GetTargets()
    ]
    keys = [p.name for p in asset.GetRelationship("thermal:dials").GetTargets()]
    if not sites or len(sites) != len(keys) or len(set(keys)) != len(keys):
        raise ValueError("Ambiguous burner/dial mapping")
    for k in keys:
        prim(k)
    size = cache.ComputeUntransformedBound(sheet).ComputeAlignedRange().GetSize()
    cap = sheet.GetAttribute("physics:mass").Get() * read(sheet, "specificHeatJkgK")
    spec = dict(
        sites=sites,
        dials=keys,
        capacity_J_K=cap,
        half_m=list(size)[:2],
        ua_W_K=read(sheet, "airConductanceWK"),
        water_kg=read(sheet, "waterKg"),
        power_W=read(asset, "maxPowerW"),
        transfer=read(asset, "transfer"),
        threshold_deg=read(asset, "ignitionDegrees"),
        full_deg=read(asset, "fullScaleDegrees"),
    )
    spec["half_m"] = [x / 2 for x in spec["half_m"]]
    if not (
        0 < cap < 1e6
        and 0 <= spec["transfer"] <= 1
        and spec["water_kg"] >= 0
        and spec["full_deg"] > spec["threshold_deg"] >= 0
    ):
        raise ValueError("Bad thermal material")
    meta = dict(
        config=cfg,
        prims=boxes,
        grid_xyz=grid["n"].tolist(),
        ports=grid["ports"],
        sealed_cells=grid["sealed"],
        binding=spec,
    )
    return grid, meta
