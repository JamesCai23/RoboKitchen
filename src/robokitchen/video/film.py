"""Geometry and optical film adapters for an offline, read-only trace."""

import numpy as np
from pxr import Gf, Sdf, Vt
from pxr import UsdGeom as G
from pxr import UsdShade as S
from scipy.spatial.transform import Rotation

_I = np.eye(3)


def _vec3(v):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, dtype=np.float32))


def _pose(prim, p, r):
    x, y, z, w = Rotation.from_matrix(r).as_quat()
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, p)))
    prim.GetAttribute("xformOp:orient").Set(
        Gf.Quatf(float(w), float(x), float(y), float(z))
    )


def _basis(direction):
    w = np.array(direction, dtype=float)
    w /= np.linalg.norm(w)
    u = np.cross([0.0, 0.0, 1.0], w)
    u /= np.linalg.norm(u)
    return np.column_stack([u, np.cross(w, u), w])


class _Pose:
    def __init__(self, stage, path, world=False):
        self.path = path
        xf = G.Xform.Define(stage, path)
        ops = xf.GetOrderedXformOps()
        if ops:
            self.move, self.turn = ops
        else:
            self.move = xf.AddTranslateOp()
            self.turn = xf.AddOrientOp(G.XformOp.PrecisionDouble)
        if world:
            xf.SetResetXformStack(True)
        self.visible = xf.CreateVisibilityAttr()
        self.show(False)

    def show(self, value):
        self.visible.Set("inherited" if value else "invisible")

    def set(self, pos, R=_I):
        if pos is None:
            self.show(False)
            return
        pos = np.asarray(pos, float)
        R = np.asarray(R, float)
        if (
            pos.shape != (3,)
            or R.shape != (3, 3)
            or not np.isfinite(pos).all()
            or not np.allclose(R.T @ R, _I, atol=2.0e-5, rtol=0)
            or np.linalg.det(R) < 0
        ):
            raise ValueError("Expected finite XYZ and a local-to-world rotation")
        self.move.Set(Gf.Vec3d(*map(float, pos)))
        x, y, z, w = Rotation.from_matrix(R).as_quat()
        self.turn.Set(Gf.Quatd(float(w), float(x), float(y), float(z)))
        self.show(True)


class Oil:
    def __init__(self, stage, loc):
        # A thin specular coating seated on the metal. Material coverage
        # follows the conserved film, not a free-surface liquid render.
        r = np.linspace(0.0001, 0.1118, 52)
        a = np.arange(160) * 2 * np.pi / 160
        xy = (r[:, None, None] * np.stack([np.cos(a), np.sin(a)], 1)).reshape(-1, 2)
        from scipy.spatial import cKDTree

        dist, self.idx = cKDTree(loc).query(xy, 4)
        self.w = 1 / (dist**2 + 1.0e-6)
        self.w /= self.w.sum(1, keepdims=True)
        self.v = np.c_[xy, np.zeros(len(xy))]
        ring = np.arange(len(xy)).reshape(len(r), len(a))
        i = ring[:-1].ravel()
        j = np.roll(ring[:-1], -1, axis=1).ravel()
        mesh = G.Mesh.Define(stage, "/World/skillet/film_sheen")
        mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(np.c_[i, i + 160, j + 160, j].astype("i").ravel())
        )
        mesh.CreateFaceVertexCountsAttr([4] * len(i))
        mesh.CreateSubdivisionSchemeAttr("none")
        self.points = mesh.CreatePointsAttr()
        self.visible = mesh.CreateVisibilityAttr()
        mat = S.Material.Define(stage, "/World/film_coat")
        sh = S.Shader.Define(stage, "/World/film_coat/shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        for name, val in [
            ("roughness", 0.175),
            ("metallic", 0.26),
            ("clearcoat", 0.51),
        ]:
            sh.CreateInput(name, Sdf.ValueTypeNames.Float).Set(val)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            (0.039, 0.033, 0.019)
        )
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        S.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    def apply(self, depth):
        h = (self.w * depth[self.idx]).sum(1)
        self.visible.Set("inherited" if h.max() > 0 else "invisible")
        self.v[:, 2] = 0.004 + np.clip(h * 0.6 - 0.00002, -0.00002, 0.00048)
        self.points.Set(_vec3(self.v))
