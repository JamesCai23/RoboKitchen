"""Configure cooking precision before Kit attaches the session stage."""

import numpy as np


def precision(stage, scale):
    """Retain exact world vertices. Change only the local convex cook units."""
    from pxr import Gf, Vt
    from pxr import PhysxSchema as X
    from pxr import UsdGeom as G
    from pxr import UsdPhysics as P

    if scale not in (1, 100):
        raise ValueError("Unknown hull scale")
    touched = 0
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(("/World/piece_", "/World/turner/")):
            continue
        if not prim.HasAPI(P.MeshCollisionAPI):
            continue
        if P.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "convexHull":
            continue
        cfg = X.PhysxConvexHullCollisionAPI.Apply(prim)
        cfg.CreateHullVertexLimitAttr(248)
        cfg.CreateMinThicknessAttr(0.0001 * scale)
        touched += 1
        if scale == 1:
            continue
        mesh = G.Mesh(prim)
        if G.Xformable(prim).GetOrderedXformOps():
            raise ValueError("Expected body-local convex cloud")
        points = mesh.GetPointsAttr()
        p = np.array(points.Get())
        enlarged = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p * scale, dtype="f"))
        points.Set(enlarged)
        mesh.GetExtentAttr().Set(G.PointBased.ComputeExtent(enlarged))
        G.Xformable(prim).AddScaleOp().Set(Gf.Vec3f(1.0 / scale))
        if np.max(abs(np.asarray(points.Get()) / scale - p)) > 1.0e-7:
            raise ValueError("Collider size changed")
    if not touched:
        raise ValueError("No session colliders")
    return stage


def support_cloud(points, limit=112):
    """Select actual source vertices by maximum missed supporting-plane distance.

    A 3D simplicial polytope with 112 vertices needs at most 220 triangles.
    This leaves room under the native facet cap even without planar merging.
    """
    from scipy.spatial import ConvexHull

    p = np.asarray(points, float)
    if len(p) <= limit:
        return p
    seeds = np.array(
        [
            [x, y, z]
            for x in (-1, 0, 1)
            for y in (-1, 0, 1)
            for z in (-1, 0, 1)
            if (x, y, z) != (0, 0, 0)
        ]
    )
    ids = np.unique(np.argmax(p @ seeds.T, axis=0))
    while len(ids) < limit:
        eq = ConvexHull(p[ids]).equations
        excess = p @ eq[:, :3].T + eq[:, 3]
        errors = excess.max(axis=0)
        if errors.max() < 0.000045:
            break
        # Select at most one sample from each of the worst eight planes.
        selected = excess[:, np.argsort(-errors)[:8]].argmax(axis=0)
        ids = np.r_[ids, [i for i in dict.fromkeys(selected) if i not in ids]][
            :limit
        ].astype(int)
    return p[ids]


def fitted(stage):
    """In-session fit for high-density tissue hulls. Retain the original tool."""
    from pxr import UsdGeom as G
    from pxr import UsdPhysics as P
    from pxr import Vt

    from robokitchen.backends.isaacsim.mesh import _hull

    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith("/World/piece_") or not prim.HasAPI(
            P.MeshCollisionAPI
        ):
            continue
        mesh = G.Mesh(prim)
        raw = np.array(mesh.GetPointsAttr().Get())
        points, faces = _hull(support_cloud(raw))
        mesh.GetPointsAttr().Set(
            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype="f"))
        )
        mesh.GetFaceVertexIndicesAttr().Set(faces.ravel().tolist())
        mesh.GetFaceVertexCountsAttr().Set([3] * len(faces))
    return precision(stage, 1)


def contact_layer(stage, width):
    """A positive food/tool contact skin, paired with a negative vessel offset.

    This leaves the nominal rest point on the pan unchanged. Independent
    objects meet at up to two skin widths of clearance. This trade-off must be
    measured against unexpanded source meshes, including the introduced gap.
    """
    from pxr import PhysxSchema as X
    from pxr import UsdPhysics as P

    if not 0 < width <= 0.00065:
        raise ValueError("Unsupported contact layer")
    for prim in stage.Traverse():
        if not prim.HasAPI(P.CollisionAPI):
            continue
        path = str(prim.GetPath())
        if path.startswith(("/World/piece_", "/World/turner/")):
            rest = width
        elif path.startswith(("/World/skillet/", "/World/HoldingVessel/")):
            rest = -width
        else:
            continue
        props = X.PhysxCollisionAPI.Apply(prim)
        props.CreateContactOffsetAttr(max(0.00025, rest + 0.0003))
        props.CreateRestOffsetAttr(rest)
    return stage
