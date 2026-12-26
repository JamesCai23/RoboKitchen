"""Closed triangle surfaces and USD authoring without loading any recipes."""
import numpy as np
from pxr import Gf, UsdGeom, Vt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def _quat(matrix):
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


def _hull(points):
    """Return a compact convex hull with consistently outward normals."""
    cloud = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    cloud = np.unique(cloud, axis=0)
    hull = ConvexHull(cloud)
    faces = hull.simplices.copy()
    a, b, c = cloud[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    inward = (normals * hull.equations[:, :3]).sum(axis=1) < 0
    faces[inward] = faces[inward, ::-1]
    used, indices = np.unique(faces.ravel(), return_inverse=True)
    return cloud[used], indices.reshape(-1, 3)


def _surface(rings):
    """Join equally sampled rings and close both ends with triangle fans."""
    length, count, _ = rings.shape
    current = np.arange((length - 1) * count)
    nxt = current - current % count + (current + 1) % count
    sides = np.column_stack((current, nxt, current + count, nxt, nxt + count, current + count))
    k = np.arange(1, count - 1)
    first = np.column_stack((np.zeros_like(k), k + 1, k))
    last = first[:, ::-1] + (length - 1) * count
    return rings.reshape(-1, 3), np.vstack((sides.reshape(-1, 3), first, last))


def _vectors(x):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x, dtype=np.float32))


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-20)


def _mesh(stage, path, points, tri, visible):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(_vectors(points))
    mesh.CreateExtentAttr(_vectors([points.min(0), points.max(0)]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(tri), 3))
    indices = np.ascontiguousarray(tri.ravel(), dtype=np.int32)
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if visible:
        a, b, c = points[tri].transpose(1, 0, 2)
        face = _unit(np.cross(b - a, c - a))
        total = np.zeros_like(points, dtype=float)
        for corner in tri.T:
            np.add.at(total, corner, face)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateNormalsAttr(_vectors(_unit(total)))
    else:
        mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    return mesh
