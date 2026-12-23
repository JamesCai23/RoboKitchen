"""Independent convex checks at recorded rigid poses, not a re-simulation."""

import csv
import json
from collections import defaultdict

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from robokitchen.scenes.kitchen.surfaces import ASSET
from robokitchen.tasks.skillet_mix import DT, NZ, N
from robokitchen.tasks.skillet_mix.shots import edit
from robokitchen.tasks.skillet_mix.turner import hulls


def convex(points, fcl):
    # Give FCL only the boundary vertices. Winding defines the outward planes.
    p = np.asarray(points, dtype=np.float64)
    ch = ConvexHull(p)
    idx = ch.simplices.copy()
    tri = p[idx]
    rev = (
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * ch.equations[:, :3]
    ).sum(1) < 0
    idx[rev] = idx[rev, ::-1]
    ids, indices = np.unique(idx.ravel(), return_inverse=True)
    faces = np.c_[np.full(len(idx), 3), indices.reshape(-1, 3)].astype("i").ravel()
    return fcl.Convex(p[ids], len(idx), faces)


def scan(folder, *, short=False):
    import fcl

    from robokitchen.backends.isaacsim.geometry import fungus_mesh, squash_mesh

    with np.load(folder / "static.npz") as s:
        clouds = []
        for i in range(N):
            v = (squash_mesh() if i < NZ else fungus_mesh())[0]
            p = v * [s["r"][i], s["r"][i], s["h"][i]]
            clouds.append([p] if i < NZ else [p[v[:, 2] >= -0.10], p[v[:, 2] < -0.10]])
        clouds.append(list(hulls()))
    shapes = []
    for i, group in enumerate(clouds):
        for vertices in group:
            shapes.append((i, convex(vertices, fcl), vertices.min(0), vertices.max(0)))
    owners = np.array([z[0] for z in shapes])
    centre = np.array([(a + b) * 0.5 for _, _, a, b in shapes])
    extent = np.array([(b - a) * 0.5 for _, _, a, b in shapes])

    def inspect(pos, R, enabled):
        basis = R[owners]
        mid = pos[owners] + np.einsum("ijk,ik->ij", basis, centre)
        rad = np.einsum("ijk,ik->ij", abs(basis), extent)
        use = enabled[owners]
        pairs = (use[:, None] & use[None, :]) & (owners[:, None] < owners[None, :])
        pairs &= np.all(
            abs(mid[:, None] - mid[None, :]) < rad[None, :] + rad[:, None], axis=-1
        )
        objects = {}
        result = defaultdict(float)
        for a, b in np.argwhere(pairs):
            for k in (a, b):
                if k not in objects:
                    i = owners[k]
                    objects[k] = fcl.CollisionObject(
                        shapes[k][1], fcl.Transform(R[i], pos[i])
                    )
            r = fcl.CollisionResult()
            if fcl.collide(
                objects[a], objects[b], fcl.CollisionRequest(enable_contact=True), r
            ):
                key = (int(owners[a]), int(owners[b]))
                result[key] = max(
                    result[key], max(c.penetration_depth for c in r.contacts) * 1000
                )
        return result

    with np.load(folder / "movie.npz") as f:
        p = np.concatenate((f["pos"], f["tip"][:, None, :3]), axis=1).astype(float)
        tool = Rotation.from_quat(f["tip"][:, 3:], scalar_first=True).as_matrix()
        rot = np.concatenate((f["rot"], tool[:, None]), axis=1).astype(float)
        use = np.c_[f["where"] == 0, f["tool"] > 0]
    # Geometric bottom of each source cloud, including all orientations.
    # Restrict this statistic to the flat central part of the pan.
    zmin = np.full_like(p[:, :, 2], np.inf)
    for i, group in enumerate(clouds):
        vertices = np.vstack(group)
        vertices = vertices[ConvexHull(vertices).vertices]
        zmin[:, i] = p[:, i, 2] + (rot[:, i, 2] @ vertices.T).min(axis=1)
    central = (np.linalg.norm(p[:, :N, :2], axis=2) < 0.075) & use[:, :N]
    low = 1000 * zmin[:, :N][central]
    rows = []
    ticks = range(len(p)) if short else [k for _, k in edit()]
    if len(ticks) != len(p):
        raise ValueError("Pose count does not match task edit")
    for t, tick in enumerate(ticks):
        res = inspect(p[t], rot[t], use[t])
        row = {"time_s": round((tick + 1) * DT, 6), "frame": t}
        for label, test in [("turner", True), ("food", False)]:
            depth, a, b = max(
                ((d, i, j) for (i, j), d in res.items() if (j == N) == test),
                default=(0.0, -1, -1),
            )
            row.update({label + "_mm": depth, label + "_i": a, label + "_j": b})
        rows.append(row)
    with (folder / "clearance.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with np.load(folder / "peak.npz") as z:
        poses = np.vstack((z["poses"], z["tool"]))
        i, j = map(int, z["ids"])
        if j == -1:
            j = N
        R = Rotation.from_quat(poses[:, 3:]).as_matrix()
        p = poses[:, :3].astype(float)
        res = inspect(p, R, np.ones(N + 1, dtype=bool))
        peak = {
            "time_s": float(z["time_s"]),
            "reported_mm": float(z["depth"]) * 1000,
            "fcl_pair_mm": res.get(tuple(sorted((i, j))), 0.0) if j >= 0 else None,
            "fcl_largest": max(([d, x, y] for (x, y), d in res.items()), default=None),
        }

        def make(idx):
            return [
                fcl.CollisionObject(g, fcl.Transform(R[k], p[k]))
                for k, g, _, _ in shapes
                if k == idx
            ]

        first = make(i)
        if j == -2:
            from pxr import Usd, UsdGeom, UsdPhysics

            stage = Usd.Stage.Open(str(ASSET))
            pan = stage.GetPrimAtPath("/World/skillet")
            cache = UsdGeom.XformCache()
            second = []
            deepest = 0.0
            for prim in Usd.PrimRange(pan):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                xform, _ = cache.ComputeRelativeTransform(prim, pan)
                local = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
                xyz = (np.c_[local, np.ones(len(local))] @ np.array(xform))[:, :3]
                # Same isolated session pose as skillet.native.isolated().
                obj = fcl.CollisionObject(convex(xyz - [0.0, 0.0, 0.004], fcl))
                second.append(obj)
                for item in first:
                    r = fcl.CollisionResult()
                    if fcl.collide(
                        item, obj, fcl.CollisionRequest(enable_contact=True), r
                    ):
                        d = max(c.penetration_depth for c in r.contacts) * 1e3
                        if d > deepest:
                            deepest = d
                            peak["pan_part"] = str(prim.GetName())
            peak["fcl_pair_mm"] = deepest
            peak["pan_shapes"] = len(second)
        else:
            second = make(j)
        if peak["fcl_pair_mm"] == 0:
            distances = [
                fcl.distance(a, b, fcl.DistanceRequest(), fcl.DistanceResult())
                for a in first
                for b in second
            ]
            peak["fcl_gap_mm"] = min(distances) * 1000
    summary = {"frames": len(rows), "peak_witness": peak}
    resting = low[abs(low) < 1.5]
    summary["floor"] = {
        "samples": len(resting),
        "median_signed_gap_mm": float(np.median(resting)) if len(resting) else None,
        "p95_signed_gap_mm": float(np.quantile(resting, 0.95))
        if len(resting)
        else None,
        "worst_below_mm": float(max(0.0, -low.min())) if len(low) else None,
    }
    for k in ("turner_mm", "food_mm"):
        d = np.array([r[k] for r in rows])
        summary[k] = {
            "peak_frame": rows[int(d.argmax())],
            "p99_mm": float(np.quantile(d, 0.99)),
            "over_1": int((d > 1).sum()),
            "over_5": int((d > 5).sum()),
        }
    (folder / "clearance.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary
