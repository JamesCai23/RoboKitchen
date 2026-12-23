"""Cross-object overlap audit with no project-specific paths, frame numbers or names."""

import math
from collections import Counter
from fnmatch import fnmatchcase

import numpy as np
from pxr import Usd
from pxr import UsdGeom as G
from pxr import UsdPhysics as P

from .instances import geometry
from .shapes import Shape, narrow


def intersects(lo, hi, changed, valid):
    # Incremental AABB broad phase. AABB hits alone never constitute a contact.
    relevant = np.flatnonzero(changed & valid)
    for start in range(0, len(relevant), 128):
        ids = relevant[start : start + 128]
        overlap = np.broadcast_to(valid, (len(ids), len(valid))).copy()
        for k in range(3):
            overlap &= hi[k, ids, None] >= lo[k, None, :] - 1e-10
            overlap &= lo[k, ids, None] <= hi[k, None, :] + 1e-10
        u, v = np.nonzero(overlap)
        for a, b in zip(ids[u].tolist(), v.tolist()):
            if a < b or (a > b and not changed[b]):
                yield min(a, b), max(a, b)


def audit(
    stage,
    times,
    tol_mm=1.0,
    mode=3,
    allow=(),
    include_internal=False,
    include=(),
    focus=(),
    self_crossings=False,
):
    if not math.isfinite(tol_mm) or tol_mm < 0:
        raise ValueError("Invalid tolerance")
    if (
        not times
        or not all(math.isfinite(t) for t in times)
        or any(a >= b for a, b in zip(times, times[1:]))
    ):
        raise ValueError("Expected increasing sample times")
    units = G.GetStageMetersPerUnit(stage)
    shapes = []
    skipped = {}
    approx = set()
    hulls = []
    instances = set()
    for p, instance in geometry(stage, times, skipped):
        path = instance.path(p) if instance else str(p.GetPath())
        if include and not any(fnmatchcase(path, pat) for pat in include):
            continue
        if instance:
            instances.add(instance.path(instance.prototype))
        try:
            if (
                mode & 2
                and p.IsA(G.Mesh)
                and p.HasAPI(P.CollisionAPI)
                and p.HasAPI(P.MeshCollisionAPI)
                and P.MeshCollisionAPI(p).GetApproximationAttr().Get() == "convexHull"
            ):
                # A concavity can be clear in the visual layer but blocked by
                # the collider. Keep both shapes, each in its own layer.
                shapes.append(
                    Shape(p, units, layers=2, use_hull=True, instance=instance)
                )
                hulls.append(path)
                if mode & 1:
                    shapes.append(Shape(p, units, layers=1, instance=instance))
            else:
                shapes.append(Shape(p, units, instance=instance))
            if p.IsA(G.Mesh) and G.Mesh(p).GetSubdivisionSchemeAttr().Get() != "none":
                approx.add(path)
        except ValueError as ex:
            skipped[path] = str(ex)
    n = len(shapes)
    selected = [
        not focus or any(fnmatchcase(shape.path, pat) for pat in focus)
        for shape in shapes
    ]
    if focus and not any(selected):
        raise ValueError("No included geometry matches --focus")
    sampled_focus = set()
    low = np.zeros((3, n))
    high = np.zeros_like(low)
    visible = np.zeros(n, bool)
    dynamic = [j for j, s in enumerate(shapes) if s.animated]
    active = {}
    events = []
    stats = Counter()
    counts = Counter()
    masks = {1: "render", 2: "collision", 3: "both"}

    def allowed(left, right):
        for entry in allow:
            a, b = entry["a"], entry["b"]
            if any(
                fnmatchcase(x, a) and fnmatchcase(y, b)
                for x, y in ((left, right), (right, left))
            ):
                return entry["reason"]
        return None

    def close(pair, sample):
        e = active.pop(pair)
        e["last"] = times[sample]
        e["samples"] = sample - e.pop("idx") + 1
        events.append(e)
        counts[e["kind"]] += e["samples"]

    checked_meshes = set()
    local_tests = {}
    for frame, t in enumerate(times):
        tc = Usd.TimeCode(t)
        cache = G.XformCache(tc)
        dirty = np.zeros(n, bool)
        for j in dynamic if frame else range(n):
            s = shapes[j]
            try:
                if not s.refresh(cache, tc, mode):
                    continue
                dirty[j] = True
                visible[j] = bool(s.mask)
                if s.mask:
                    if selected[j]:
                        sampled_focus.add(j)
                    low[:, j], high[:, j] = s.lo, s.hi
            except (RuntimeError, ValueError, TypeError, IndexError, KeyError) as exc:
                skipped[s.path] = f"{exc} at {t}"
                visible[j] = False
                s.matrix = None
                dirty[j] = True
        stale = {p for p in active if dirty[p[0]] or dirty[p[1]]}
        if self_crossings:
            from .selfmesh import crossing

            for index in np.flatnonzero(dirty & visible):
                i = int(index)
                s = shapes[i]
                if not selected[i] or not s.mesh or s.kind != "Mesh":
                    continue
                checked_meshes.add(s.path)
                # Rigid transformations preserve the local intersection.
                if (
                    i not in local_tests
                    or s.rebuild
                    or local_tests[i][0] is not s.local
                ):
                    local_tests[i] = (s.local, crossing(s.v, s.f))
                    stats["mesh_self_evaluations"] += 1
                    stats["mesh_self_triangle_tests"] += local_tests[i][1][0]
                _, hits, length, point, pair = local_tests[i][1]
                if not hits:
                    continue
                key = (i, i)
                if key in active and active[key]["layer"] != masks[s.mask]:
                    close(key, frame - 1)
                if key not in active:
                    active[key] = dict(
                        a=s.path,
                        b=s.path,
                        body_a=s.owner,
                        body_b=s.owner,
                        dynamic=s.animated,
                        layer=masks[s.mask],
                        kind="self_crossing",
                        first=t,
                        idx=frame,
                        peak=t,
                        depth_mm=None,
                        point_m=None,
                        crossing_length_mm=0.0,
                        allowed=allowed(s.path, s.path),
                    )
                e = active[key]
                if t == e["peak"] or length * 1000 > e["crossing_length_mm"]:
                    e.update(
                        peak=t,
                        triangles=pair,
                        crossing_length_mm=round(length * 1000, 8),
                        pairs_at_peak=hits,
                        point_m=np.round(s.origin + s.rot @ point, 7).tolist(),
                    )
                stale.discard(key)
        for i, j in intersects(low, high, dirty, visible):
            if not selected[i] and not selected[j]:
                continue
            a, b = shapes[i], shapes[j]
            common = a.mask & b.mask
            if not common:
                continue
            if not include_internal and a.owner and a.owner == b.owner:
                stats["same_body_candidates"] += 1
                continue
            stats["narrow_tests"] += 1
            result = narrow(a, b, tol_mm * 0.001)
            if result is None:
                continue
            kind, d, point = result
            key = (i, j)
            if key in active and (
                active[key]["kind"] != kind or active[key]["layer"] != masks[common]
            ):
                close(key, frame - 1)
            if key not in active:
                active[key] = dict(
                    a=a.path,
                    b=b.path,
                    body_a=a.owner,
                    body_b=b.owner,
                    dynamic=a.animated or b.animated,
                    layer=masks[common],
                    kind=kind,
                    first=t,
                    idx=frame,
                    peak=t,
                    depth_mm=None,
                    point_m=None,
                    allowed=allowed(a.path, b.path),
                )
            e = active[key]
            if e["peak"] == t or d is not None and d * 1000 > (e["depth_mm"] or 0.0):
                e["depth_mm"] = None if d is None else round(d * 1000, 5)
                e["peak"] = t
                e["point_m"] = (
                    np.round(point, 6).tolist()
                    if point is not None and np.isfinite(point).all()
                    else None
                )
            stale.discard(key)
        for key in stale:
            close(key, frame - 1)
        if frame % 100 == 0:
            print(
                "geometry",
                frame,
                "of",
                len(times),
                "tests",
                stats["narrow_tests"],
                flush=True,
            )
    for key in list(active):
        close(key, len(times) - 1)
    events.sort(
        key=lambda x: (
            bool(x["allowed"]),
            x["kind"] in ("touch", "surface"),
            -(x["depth_mm"] or 0),
            x["first"],
            x["a"],
            x["b"],
        )
    )
    failed = [
        e
        for e in events
        if not e["allowed"]
        and e["kind"] in ("penetration", "embedded", "contained", "self_crossing")
    ]
    review = [e for e in events if not e["allowed"] and e["kind"] == "surface"]
    return dict(
        units_m=units,
        authored_units=bool(stage.HasAuthoredMetadata("metersPerUnit")),
        times=times,
        tolerance_mm=tol_mm,
        mode=masks[mode],
        include_internal=include_internal,
        self_crossings=self_crossings,
        self_checked_meshes=len(checked_meshes),
        include=list(include or ()),
        focus=list(focus or ()),
        focus_shapes=sum(selected),
        visible_focus_shapes=len(sampled_focus),
        shapes=n,
        expanded_point_instances=len(instances),
        dynamic_shapes=len(dynamic),
        stats=dict(stats),
        skipped=skipped,
        control_cages=sorted(approx),
        collision_hulls=hulls,
        sample_counts=dict(counts),
        unapproved_intervals=len(failed),
        surface_intervals=len(review),
        allowed_intervals=sum(bool(e["allowed"]) for e in events),
        status="fail"
        if failed
        else "review"
        if review
        or skipped
        or not n
        or approx
        or not visible.any()
        or self_crossings
        and not checked_meshes
        or not sampled_focus
        else "clear_at_samples",
        events=events,
    )
