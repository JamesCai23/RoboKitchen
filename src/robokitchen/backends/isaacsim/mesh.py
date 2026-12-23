import numpy as np
from pxr import Gf, Vt
from pxr import UsdGeom as G
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def _vec(value):
    return Gf.Vec3f(*map(float, value))


def _quat(matrix):
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return Gf.Quatf(float(w), _vec((x, y, z)))


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-20)


def _hull(points):
    # Drop every non-extreme point. The USD soup describes the actual closed
    # convex solid, not just points relying on a downstream convex cooker.
    points = np.unique(np.asarray(points).reshape(-1, 3).astype("f"), axis=0)
    hull = ConvexHull(points)
    tri = hull.simplices.copy()
    a, b, c = points[tri].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0.0
    tri[flip] = tri[flip, ::-1]
    used, remap = np.unique(tri.ravel(), return_inverse=True)
    return points[used], remap.reshape(-1, 3)


def _surface(rings):
    """Loft equally sampled closed rings. Cap ends with signed triangles."""
    length, count, _ = rings.shape
    i = np.arange((length - 1) * count)
    j = i - i % count + (i + 1) % count
    side = np.stack(
        [
            np.column_stack((i, j, i + count)),
            np.column_stack((j, j + count, i + count)),
        ],
        axis=1,
    ).reshape(-1, 3)
    # End rings are convex by construction.
    k = np.arange(1, count - 1)
    first = np.column_stack((k * 0, k + 1, k))
    last = first[:, ::-1] + (length - 1) * count
    return rings.reshape(-1, 3), np.vstack((side, first, last))


def _mesh(stage, path, points, tri, visible):
    g = G.Mesh.Define(stage, path)
    to_vec = lambda x: Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x, dtype="f"))
    g.CreatePointsAttr(to_vec(points))
    g.CreateExtentAttr(to_vec([points.min(0), points.max(0)]))
    g.CreateFaceVertexCountsAttr(Vt.IntArray(len(tri), 3))
    g.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(np.ascontiguousarray(tri.ravel(), dtype="i"))
    )
    g.CreateSubdivisionSchemeAttr("none")
    if visible:
        a, b, c = points[tri].transpose(1, 0, 2)
        normal = _unit(np.cross(b - a, c - a))
        n = np.zeros_like(points, dtype=float)
        for i in range(3):
            np.add.at(n, tri[:, i], normal)
        g.SetNormalsInterpolation("vertex")
        g.CreateNormalsAttr(to_vec(_unit(n)))
    else:
        g.CreateVisibilityAttr("invisible")
        g.CreatePurposeAttr("guide")
    return g
