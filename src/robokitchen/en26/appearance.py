"""Inspect matched EN26 materials on a fresh, non-running USD stage."""
from pathlib import Path

from .registry import HERE, IDS, check, read


def _entry(task, directory):
    if directory is None:
        from robokitchen.data import asset_path
        directory = asset_path("materials/en26")
    base = Path(directory).resolve(strict=True)
    index = read(base / "index.json")
    check(index["schema"] == 1 and index["scope"] == "reset-only", "unknown material format")
    check(task in IDS and task in index["tasks"], f"{task}: no EN26 material layer")
    item = index["tasks"][task]
    check(item["revision"] == read(HERE / "catalog.json")[task]["revision"],
          f"{task}: code and asset versions differ")
    for field in ("layer", "sample"):
        if field in item:
            name = Path(item[field])
            check(not name.is_absolute() and ".." not in name.parts, f"{task}: invalid asset name")
    return base, item


def open_sample(task, *, directory=None):
    """Inspect one isolated ingredient, without the task runtime or scene."""
    from pxr import Usd
    base, item = _entry(task, directory)
    check("sample" in item, f"{task}: no standalone ingredient")
    stage = Usd.Stage.Open(str(base / item["sample"]))
    check(stage.GetDefaultPrim().GetPath().pathString == "/Ingredient", "missing ingredient")
    return stage


def open_preview(scene, task, *, directory=None):
    """Open only an authored reset file. Never attach an overlay to a live session."""
    from pxr import Usd, UsdGeom, UsdShade
    base, item = _entry(task, directory)
    filename = Path(scene).resolve(strict=True)
    with Usd.StageCacheContext(Usd.BlockStageCaches):
        stage = Usd.Stage.Open(str(filename))
    world = stage.GetPrimAtPath("/World")
    for key, expected in (("task", task), ("revision", item["revision"]),
                          ("kitchen", "kitchen_" + task[:2]), ("initialization", "authored-reset")):
        check(world and world.GetAttribute("robokitchen:" + key).Get() == expected,
              f"{task}: mismatched {key} in scene")
    for path, n in item["vertices"].items():
        mesh = UsdGeom.Mesh.Get(stage, path)
        check(mesh and len(mesh.GetPointsAttr().Get()) == n, f"{task}: changed mesh {path}")
    stage.GetSessionLayer().subLayerPaths.append(str(base / item["layer"]))
    for path, n in item["vertices"].items():
        mesh = UsdGeom.Mesh.Get(stage, path)
        colors = mesh.GetDisplayColorPrimvar()
        check(colors.GetInterpolation() == "vertex" and len(colors.Get()) == n,
              f"{task}: missing vertex color on {path}")
        material = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        check(bool(material), f"{task}: no material on {path}")
        if item["kind"] == "preview-surface":
            check(material.GetPrim().GetName().startswith("EN26_"), f"{task}: binding lost on {path}")
    stage.SetEditTarget(stage.GetSessionLayer())
    return stage
