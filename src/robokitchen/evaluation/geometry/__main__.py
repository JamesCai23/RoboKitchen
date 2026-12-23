"""Code-only geometry review. No robot metadata, image models or camera calibration required."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import trimesh as tm
import yaml
from pxr import Gf, Usd
from pxr import UsdGeom as G

from .audit import audit
from .report import publish, verify
from .storage import digest


def open_stage(source, scale=None):
    if source.suffix.lower() in (".usda", ".usdc", ".usd", ".usdz"):
        s = Usd.Stage.Open(str(source))
        if not s:
            raise ValueError("Cannot open stage")
        if scale is not None:
            with Usd.EditContext(s, s.GetSessionLayer()):
                G.SetStageMetersPerUnit(s, scale)
        return s
    raw = tm.load_scene(str(source), process=False)
    s = Usd.Stage.CreateInMemory()
    G.SetStageMetersPerUnit(
        s,
        scale
        if scale
        else (tm.units.unit_conversion(raw.units, "m") if raw.units else 1.0),
    )
    for j, node in enumerate(raw.graph.nodes_geometry):
        mat, key = raw.graph[node]
        g = raw.geometry[key]
        if not isinstance(g, tm.Trimesh):
            raise ValueError("Non-triangle input " + str(node))
        m = G.Mesh.Define(s, "/Scene/part_" + str(j))
        m.GetPrim().SetDisplayName(str(node))
        m.CreatePointsAttr(np.asarray(g.vertices, dtype=np.float32))
        m.CreateFaceVertexCountsAttr([3] * len(g.faces))
        m.CreateFaceVertexIndicesAttr(g.faces.ravel().astype(np.int32))
        m.CreateSubdivisionSchemeAttr("none")
        m.AddTransformOp().Set(Gf.Matrix4d(*mat.T.ravel().tolist()))
    return s


def sample_times(stage, args):
    # Include author-supplied fractional keys, even when the stage declares
    # an integral playback range. The regularly spaced grid is retained.
    extra = getattr(args, "knots", False)
    if args.times is not None:
        if extra or args.start is not None or args.end is not None or args.step != 1:
            raise ValueError("Use either --times or a sampled range")
        return [float(x) for x in args.times.split(",")]
    authored = stage.HasAuthoredTimeCodeRange()
    start = args.start if args.start is not None else stage.GetStartTimeCode()
    end = args.end if args.end is not None else stage.GetEndTimeCode()
    knots = set()
    if extra or not authored:
        # Layer samples include visibility changes, mesh point samples and
        # instance ID changes, along with the usual XformOp animation.
        for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            for attr in p.GetAttributes():
                if attr.GetNumTimeSamples():
                    knots.update(attr.GetTimeSamples())
        if knots and not authored:
            if args.start is None:
                start = min(knots)
            if args.end is None:
                end = max(knots)
    if (
        not all(math.isfinite(x) for x in (start, end, args.step))
        or args.step <= 0
        or end < start
    ):
        raise ValueError("Invalid time range")
    if (end - start) / args.step > 1_000_000:
        raise ValueError("Split the audit into windows of at most one million steps")
    n = int(math.ceil((end - start) / args.step))
    grid = {start + j * args.step for j in range(n)}
    grid.update((start, end))
    if extra:
        grid.update(t for t in knots if start <= t <= end)
    return sorted(grid)


def main():
    p = argparse.ArgumentParser(prog="robokitchen-geometry")
    p.add_argument("--scene", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--step", type=float, default=1.0)
    p.add_argument("--times")
    p.add_argument(
        "--knots",
        action="store_true",
        help="Add all authored USD time samples in the selected range",
    )
    p.add_argument(
        "--focus",
        action="append",
        default=[],
        help="Only test pairs with at least one matching geometry path. Other shapes remain obstacles.",
    )
    p.add_argument("--allow", type=Path)
    p.add_argument("--tol-mm", type=float, default=1.0)
    p.add_argument("--meters-per-unit", type=float)
    p.add_argument("--mode", choices=["render", "collision", "both"], default="both")
    p.add_argument(
        "--include",
        action="append",
        default=[],
        help="Only check paths matching one of these shell globs",
    )
    p.add_argument(
        "--self-crossings",
        action="store_true",
        help="Also check transverse intersections of nonincident triangles within each included mesh",
    )
    p.add_argument("--include-internal", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.scene is None or args.out is None:
        p.error("Supply --scene FILE --out DIRECTORY")
    source = args.scene.resolve()
    root = args.out.resolve()
    if args.check:
        summary = verify(root)
        if Path(summary["source"]) != source:
            p.error("Audit is for another source")
        print(summary["status"])
        return
    if root.exists():
        p.error("Choose an unused output or audit id")
    if not source.is_file():
        p.error("Missing geometry source")
    if args.meters_per_unit is not None and not (
        math.isfinite(args.meters_per_unit) and args.meters_per_unit > 0
    ):
        p.error("Invalid metres per unit")
    entries = yaml.safe_load(args.allow.read_text()) if args.allow else []
    if not isinstance(entries, list) or not all(
        all(isinstance(r.get(k), str) and r[k].strip() for k in ["a", "b", "reason"])
        for r in entries
    ):
        p.error("Allow rules require a, b and reason")
    original = digest(source)
    stage = open_stage(source, args.meters_per_unit)
    if stage.GetCompositionErrors():
        raise ValueError(str(stage.GetCompositionErrors()))
    times = sample_times(stage, args)
    result = audit(
        stage,
        times,
        args.tol_mm,
        dict(render=1, collision=2, both=3)[args.mode],
        entries,
        args.include_internal,
        args.include,
        args.focus,
        args.self_crossings,
    )
    if original != digest(source):
        raise ValueError("Scene changed during audit")
    options = dict(
        allow=entries,
        argv=sys.argv[1:],
    )
    publish(root, result, source, stage, options)
    if args.strict and result["status"] != "clear_at_samples":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
