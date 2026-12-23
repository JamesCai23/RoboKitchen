"""Material-space bindings for an edge-on half moon and a whole button mushroom."""

from functools import lru_cache

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from robokitchen.backends.isaacsim.mesh import _surface
from robokitchen.data import asset_path
from robokitchen.tasks.skillet_mix import NZ
from robokitchen.tasks.skillet_mix.turner import rings

ASSETS = asset_path("assets")


def normals(v, t):
    a, b, c = v[t].transpose(1, 0, 2)
    f = np.cross(b - a, c - a)
    n = sum(np.stack([np.bincount(j, k, len(v)) for k in f.T], 1) for j in t.T)
    return n / np.maximum(1.0e-15, np.linalg.norm(n, axis=1, keepdims=True))


@lru_cache(None)
def squash_mesh():
    theta = np.linspace(0, np.pi, 46)
    x = np.r_[np.cos(theta), np.linspace(-0.955, 0.955, 27)]
    y = np.r_[np.sin(theta), np.zeros(27)] - 0.4244
    profiles = (
        [(u, -0.5) for u in np.linspace(0.025, 0.944, 18)]
        + [
            (0.98, -0.49),
            (1.0, -0.435),
            (1.0, -0.26),
            (1.0, 0),
            (1.0, 0.26),
            (1.0, 0.435),
            (0.98, 0.49),
        ]
        + [(u, 0.5) for u in np.linspace(0.944, 0.025, 18)]
    )
    v, t = _surface(
        np.array([np.c_[x * u, y * u, np.full(len(x), h)] for u, h in profiles])
    )
    q = np.hypot(v[:, 0], v[:, 1] + 0.4244)
    v[:, 0] *= 1 + 0.014 * np.sin(v[:, 1] * 13 + v[:, 2] * 0.6)
    tex = (
        np.array(
            Image.open(ASSETS / "zucchini/texture/zucchini_cut.png").convert("RGB")
        )
        / 255.0
    )
    st = np.c_[0.5 - v[:, 1] * 0.4 - 0.17, 0.5 + v[:, 0] * 0.406]
    c = tex[tuple(np.rint(st * (np.array(tex.shape[:2]) - 1)).astype(int).T)] ** 2.2
    skin = q > 0.959
    c[skin] = [0.018, 0.071, 0.011]
    c[(q > 0.90) & ~skin] *= [0.65, 0.92, 0.36]
    return v, t, c, skin


@lru_cache(None)
def fungus_mesh(*, closed=False):
    s = Usd.Stage.Open(str(ASSETS / "mushroom/model.usdc"))
    mesh = UsdGeom.Mesh(s.GetPrimAtPath("/Ingredient/Body"))
    p = np.asarray(mesh.GetPointsAttr().Get(), float)
    c = np.asarray(mesh.GetDisplayColorAttr().Get(), float)
    t = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    if closed:
        # Grid welding can pinch the thin gills into non-manifold edges.
        # Preserve the connected registered surface and rebind its colours.
        import manifold3d as manifold

        solid = manifold.Manifold(manifold.Mesh64(p.copy(), t.astype(np.uint64)))
        simplified = solid.simplify(0.000065)
        if simplified.status() != manifold.Error.NoError or simplified.volume() <= 0:
            raise ValueError("Invalid mushroom surface")
        tri = simplified.to_mesh64()
        v = tri.vert_properties[:, :3].copy()
        t = tri.tri_verts.astype(np.int32)
        c = c[cKDTree(p).query(v)[1]]
    else:
        # Merge near-identical vertices before uploading the same asset 12 times.
        _, ids = np.unique(np.rint(p / 0.00126), axis=0, return_inverse=True)
        ids = ids.ravel()
        n = np.bincount(ids)
        v, c = [np.array([np.bincount(ids, f) / n for f in a.T]).T for a in (p, c)]
        t = ids[t]
        t = t[np.all(np.diff(np.sort(t), axis=1) > 0, axis=1)]
    v /= np.max(abs(v), axis=0) * [1.0, 1.0, 2.0]
    # Align the cap shoulder and stem to the ellipsoid and stem collision proxies.
    v[:, 2] = np.interp(v[:, 2], [-0.5, -0.29, -0.1, 0.5], [-0.46, -0.18, 0.03, 0.5])
    stem = (v[:, 2] < -0.095) & (np.hypot(*v[:, :2].T) < 0.50)
    gill = (v[:, 2] < -0.13) & ~stem
    tone = np.clip(0.61 + 0.8 * (c[:, 0] - 0.21), 0.18, 0.82)[:, None]
    c = tone * [1.0, 0.88, 0.71]
    c[stem] *= 0.92
    c[gill] *= [0.47, 0.32, 0.22]
    return v, t, c, stem


def ingredient(i, static, *, closed=False):
    z = i < NZ
    v, t, c, mask = squash_mesh() if z else fungus_mesh(closed=closed)
    rng = np.random.default_rng(340 + i)
    v = v.copy()
    c = c.copy()
    size = np.array([static["r"][i], static["r"][i], static["h"][i]])
    # The same microstructure follows the piece through rotation and inversion.
    a = np.arctan2(v[:, 1], v[:, 0])
    phase = rng.uniform(0, 6.28)
    pattern = np.sin(
        v @ rng.normal(size=(3, 9)) * np.geomspace(5.0, 100.0, 9) + phase
    ).mean(1)
    c *= (
        1 + pattern[:, None] * 0.32 + rng.normal(0, 0.045, (len(v), 1))
    ) * rng.uniform(0.91, 1.08)
    if z:
        c[mask] *= (
            1 + 0.38 * np.sin(35 * a[mask] + phase) + 0.25 * np.sin(91 * a[mask])
        )[:, None]
        v[:, 2] += 0.012 * pattern
    else:
        v[:, :2] *= (1 + 0.014 * np.sin(7 * a + phase) + 0.012 * pattern)[:, None]
        v[:, 2] += 0.012 * pattern
    v *= size
    ids = np.flatnonzero(static["id"] == i)
    dist, k = cKDTree(static["cell"][ids]).query(v, 4)
    w = 1 / (dist**2 + 0.000001)
    return v, t, c, ids[k], w / w.sum(1, keepdims=True), pattern


def spatula(original=False):
    v, t = _surface(rings(original))
    c = np.multiply(
        [0.53, 0.247, 0.092],
        (1.0 + 0.10 * np.sin(v[:, 1:2] * 2200 + np.sin(v[:, :1] * 90))),
    )
    return v, t, c


def dish():
    a = np.linspace(0, 2 * np.pi, 112, endpoint=False)
    rings = [
        (0.01, -0.009),
        (0.083, -0.009),
        (0.104, -0.007),
        (0.127, 0.004),
        (0.145, 0.039),
        (0.146, 0.047),
        (0.145, 0.048),
        (0.143, 0.048),
        (0.141, 0.045),
        (0.127, 0.014),
        (0.112, 0),
        (0.07, 0),
        (0.01, 0),
    ]
    v, t = _surface(
        np.array(
            [np.c_[r * np.cos(a), r * np.sin(a), np.full(len(a), h)] for r, h in rings]
        )
    )
    color = np.where((v[:, 2] > 0.046)[:, None], [0.21, 0.36, 0.34], [0.78, 0.72, 0.61])
    return v, t, color


class Piece:
    def __init__(self, i, static, *, closed=False):
        self.i = i
        self.v, self.t, self.c, self.ids, self.w, self.noise = ingredient(
            i, static, closed=closed
        )
        self.n = normals(self.v, self.t)
        self.rng = np.random.default_rng(230 + i)
        self.dots = self.rng.choice(len(self.v), 42, replace=False)

    def evaluate(self, d):
        i = self.i
        z = i < NZ
        wet, soft, brown, char = np.einsum("ijk,ij->ki", d["fields"][self.ids], self.w)
        dry = np.maximum(0.0, 1 - wet)
        oil = min(1.0, d["coat"][i] / 0.00019)
        herb = min(1.0, d["attached"][1, i] / 0.000018)
        caramel = np.clip(
            brown * (1.54 + 0.81 * self.noise)
            + 0.42 * dry
            + 0.161 * herb
            + 0.47 * soft * np.maximum(self.noise, 0.0),
            0,
            1.15,
        )
        fade = (1.0 if z else 0.72) * soft + 0.46 * dry + 0.06 * oil
        density = fade[:, None] * ([0.82, 1.04, 2.36] if z else [1.23, 1.84, 2.81])
        density += caramel[:, None] * [1.15, 2.75, 4.65] + char[:, None] * [5, 4, 3]
        color = self.c * np.exp(-density)
        v = self.v * d["scale"][i]
        if "offset_m" in d:
            v = v + np.einsum("ijk,ij->ik", d["offset_m"][self.ids], self.w)
            return v, color, 0.46 - 0.19 * oil - 0.045 * wet.mean()
        # Local collapse and edge curl from the actual tissue state.
        v = v + self.n * ((0.00065 * self.noise - 0.00045) * dry)[:, None]
        if z:
            v[:, 2] += 0.00175 * (v[:, 0] / 0.022) ** 2 * (soft - 0.22)
        return v, color, 0.46 - 0.19 * oil - 0.045 * wet.mean()


def tool_pose(tip):
    return tip[:3], Rotation.from_quat(tip[3:], scalar_first=True).as_matrix()
