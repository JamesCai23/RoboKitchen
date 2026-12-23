"""Offline Kit renderer. Pose and shader inputs only come from the solved trace."""

import json

import numpy as np
from PIL import Image
from pxr import Sdf
from pxr import UsdGeom as G
from pxr import UsdShade as S

from robokitchen.backends.isaacsim.geometry import (
    Piece,
    dish,
    normals,
    spatula,
    tool_pose,
)
from robokitchen.backends.isaacsim.mesh import _mesh, _surface
from robokitchen.scenes.kitchen.surfaces import pose, prim
from robokitchen.tasks.skillet_mix import CFG, DT, N
from robokitchen.tasks.skillet_mix.shots import SHOTS, edit

from .film import Oil, _basis, _Pose, _pose, _vec3


class Mesh:
    def __init__(self, stage, name, v, t, c, rough=0.42, coat=0.22):
        self.faces = t if name.startswith("Veg") else None
        self.pose = _Pose(stage, "/World/Study" + name)
        root = self.pose.path
        self.geo = mesh = _mesh(stage, root + "/Body", v, t, True)
        mesh.CreateDoubleSidedAttr(True)
        self.c = mesh.CreateDisplayColorPrimvar("vertex")
        self.c.Set(_vec3(c))
        mat = S.Material.Define(stage, root + "/material")
        sh = S.Shader.Define(stage, root + "/material/look")
        sh.CreateIdAttr("UsdPreviewSurface")
        reader = S.Shader.Define(stage, root + "/material/rgb")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        T = Sdf.ValueTypeNames
        reader.CreateInput("varname", T.String).Set("displayColor")
        sh.CreateInput("diffuseColor", T.Color3f).ConnectToSource(
            reader.CreateOutput("result", T.Float3)
        )
        self.rough = sh.CreateInput("roughness", T.Float)
        self.rough.Set(rough)
        sh.CreateInput("clearcoat", T.Float).Set(coat)
        sh.CreateInput("clearcoatRoughness", T.Float).Set(0.16)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        S.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    def update(self, v, c, rough):
        self.geo.GetPointsAttr().Set(_vec3(v))
        if self.faces is not None:
            self.geo.GetNormalsAttr().Set(_vec3(normals(v, self.faces)))
            self.geo.GetExtentAttr().Set(_vec3(np.stack([v.min(0), v.max(0)])))
        self.c.Set(_vec3(c))
        self.rough.Set(float(rough))


class Flecks:
    """One batch of small irregular solids sampled from the free and attached inventories."""

    def __init__(self, stage, xy):
        self.xy = xy
        self.i = np.repeat(np.flatnonzero(np.linalg.norm(xy, axis=1) < 0.109), 4)
        rng = np.random.default_rng(36)
        self.drop_count = 360
        n = len(self.i) + N * 42 + self.drop_count
        self.air = rng.uniform(0, 1, (self.drop_count, 4))
        self.land = rng.normal(0, 1, (self.drop_count, 2))
        self.offset = rng.uniform(-0.0048, 0.0048, (len(self.i), 2))
        self.portion = rng.gamma(0.32, 1, (len(self.i) // 4, 4))
        self.portion = (self.portion / self.portion.sum(1)[:, None]).ravel()
        self.albedo = rng.uniform(0.52, 1.07, (n, 1))
        self.basis = np.array(
            [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1.0]]
        )
        top = np.array([(j, (j + 1) % 4, 4) for j in range(4)])
        tri = np.vstack([top, top[:, [1, 0, 2]] + [0, 0, 1]])
        idx = (np.arange(n)[:, None, None] * 6 + tri).reshape(-1, 3)
        self.basis = (
            self.basis[None] * rng.uniform(0.7, 1.4, (n, 1, 3)) * [1.35, 1, 0.55]
        )
        angle = rng.uniform(-np.pi, np.pi, (n, 1))
        x, y = self.basis[:, :, 0].copy(), self.basis[:, :, 1].copy()
        self.basis[:, :, 0] = x * np.cos(angle) - y * np.sin(angle)
        self.basis[:, :, 1] = y * np.cos(angle) + x * np.sin(angle)
        # Keep the chopped pieces irregular but stable through camera cuts.
        self.basis[:, :4, :2] += rng.uniform(-0.26, 0.26, (n, 4, 2))
        self.basis *= rng.uniform(0.50, 1.08, (n, 1, 1))
        self.p = rng.random(n)
        self.geo = Mesh(
            stage,
            "Aromatics",
            self.basis.reshape(-1, 3),
            idx,
            np.ones((n * 6, 3)),
            0.39,
        )
        self.geo.geo.GetExtentAttr().Set(_vec3(np.array([[-1, -1, -1], [1, 1, 1]])))

    def apply(self, origin, d, anchors, t):
        i = self.i
        pan_size = np.minimum(
            0.00235,
            0.00140
            * (self.portion * np.maximum(0, d["season"][2, i]) / 1.0e-6) ** (1 / 3),
        )
        pan_pos = np.c_[self.xy[i] + self.offset, 0.00022 + pan_size * 0.39]
        pieces = np.repeat(np.clip(d["attached"][2] * 2.6e4, 0, 1) ** 0.5, 42)
        size = np.r_[pan_size, 0.0012 * pieces, np.zeros(self.drop_count)]
        center = np.vstack(
            [pan_pos, anchors.reshape(-1, 3), np.zeros((self.drop_count, 3))]
        )
        # The bulk model records solids together. Separate visual accents follow
        # the delivered fractions, with a continuous heat tint for the aromatics.
        amount = {
            key: np.clip((t - start + DT) / dur, 0.0, 1.0)
            for start, dur, key, _ in CFG["doses"]
        }
        cook = np.clip((d["metal"][i] - 110.0) / 80, 0, 1)
        tint = np.r_[cook, np.full(N * 42 + self.drop_count, cook.mean())]
        col = np.tile([0.028, 0.014, 0.007], (len(size), 1))
        onions = self.p * 1.25 < amount["onion"]
        col[onions] = [0.91, 0.72, 0.4] - tint[onions, None] * [0.52, 0.63, 0.5]
        col[self.p < 0.19 * amount["garlic"]] = [0.83, 0.62, 0.29]
        col[(self.p > 0.21) & (self.p < 0.21 + 0.17 * amount["herbs"])] = [
            0.035,
            0.114,
            0.009,
        ]
        garnish = np.clip((0.48 * amount["parsley"] - self.p) * 12, 0, 1)[:, None]
        col = col * (1.0 - garnish) + garnish * [0.019, 0.082, 0.011]
        size *= 1.0 + 0.37 * garnish[:, 0]
        # Visualization of the last 180 ms of a sprinkle. These one-way
        # particles disappear when the prescribed dose enters the film model.
        style = {
            "pepper": (0.0008, [0.025, 0.015, 0.008]),
            "onion": (0.0026, [0.85, 0.68, 0.41]),
            "garlic": (0.00195, [0.87, 0.65, 0.29]),
            "herbs": (0.0012, [0.061, 0.13, 0.011]),
            "parsley": (0.00155, [0.024, 0.13, 0.015]),
        }
        for start, dur, name, _ in CFG["doses"]:
            if name not in style or not start <= t < start + dur:
                continue
            dt = (t - start) / dur
            remaining = (self.air[:, 0] - dt) * dur
            pick = (remaining >= 0) & (remaining <= 0.18)
            ids = np.flatnonzero(pick) + len(size) - self.drop_count
            left = remaining[pick]
            a = 3.2 * (t - start + left)
            xy = np.c_[0.038 * np.cos(a), 0.044 * np.sin(a)] + 0.026 * self.land[pick]
            if name == "parsley":
                xy = 0.045 * self.land[pick]
            xy *= np.minimum(
                1.0, 0.108 / np.maximum(np.linalg.norm(xy, axis=1), 0.001)
            )[:, None]
            center[ids, :2] = xy - left[:, None] * [0.083, 0.036]
            center[ids, 2] = (0.024 if name == "parsley" else 0.001) + left * (
                1.94 - 4.905 * left
            )
            size[ids] = style[name][0] * (0.6 + 0.67 * self.air[pick, 1])
            col[ids] = style[name][1]
        col = np.maximum(0.009, col)
        # Attached flecks follow the rigid pose of the food as well as
        # their moving surface anchors. Free grains remain in pan space.
        offsets = self.basis.copy()
        part = offsets[len(self.i) : len(self.i) + N * 42].reshape(N, -1, 3)
        part[:] = part @ d["rot"].transpose(0, 2, 1)
        self.geo.pose.set(origin)
        self.geo.update(
            (center[:, None] + offsets * size[:, None, None]).reshape(-1, 3),
            np.repeat(col * self.albedo, 6, axis=0),
            0.35,
        )


def stream(stage):
    a = np.linspace(0, np.pi * 2, 14, endpoint=False)
    rings = np.array(
        [np.c_[np.cos(a), np.sin(a), np.full_like(a, s)] for s in np.linspace(0, 1, 32)]
    )
    v, t = _surface(rings)
    return Mesh(stage, "Pour", v, t, np.ones_like(v), 0.13, 0.6), v


def view(mode, t, u):
    # Height, horizontal field width and rotation deliberately differ by cut.
    x, y, z, width, yaw = {
        "oil": (0.0, 0.0, 0.015, 0.273, 0.0),
        "drop": (0.0, 0.0, 0.023, 0.385, -0.15),
        "macro": (0.0, -0.034, 0.019, 0.213, 0.19),
        "season": (0.003, 0.004, 0.016, 0.311, 0.12),
        "onion": (0.0, 0.0, 0.012, 0.254, -0.25),
        "top": (0.0, 0.0, 0.019, 0.425, 0.11),
        "pour": (0.0, 0.0, 0.019, 0.37, -0.10),
        "reserve": (0.0, 0.0, 0.022, 0.36, 0.05),
        "plate": (0.0, 0.0, 0.022, 0.37, 0.04),
        "hero": (0.0, 0.0, 0.020, 0.294, -0.2),
    }[mode]
    pitch = {
        "top": 0.14,
        "oil": 0.38,
        "drop": 0.55,
        "macro": 0.96,
        "hero": 0.88,
        "pour": 0.61,
    }.get(mode, 0.51)
    yaw += u * 0.078
    Q = _basis(
        [np.sin(pitch) * np.sin(yaw), -np.sin(pitch) * np.cos(yaw), np.cos(pitch)]
    )
    return np.array([x, y, z]) + Q[:, 2] * width * (1 - 0.038 * u) * 56 / 36, Q


def render(stage, folder, preview=False):
    import carb
    import omni.replicator.core as rep

    for k, val in {
        "post/aa/op": 3,
        "post/dlss/execMode": 2,
        "indirectDiffuse/enabled": True,
        "ambientOcclusion/enabled": True,
    }.items():
        carb.settings.get_settings().set("/rtx/" + k, val)
    test = preview
    bowl = np.asarray(
        json.loads((folder / "summary.json").read_text())["bowl_center_m"]
    )
    dest = folder / ("draft" if test else "frames")
    dest.mkdir(exist_ok=True)
    with np.load(folder / "static.npz") as a:
        static = dict(a)
    with np.load(folder / "movie.npz") as a:
        data = {k: a[k] for k in a if k != "pcm"}
    for p in stage.GetPrimAtPath("/World").GetChildren():
        if p.GetName().startswith("bite_") or p.GetName() in ("spatula", "wok"):
            p.SetActive(False)
    base = pose(stage, "skillet")[0]
    _pose(prim(stage, "skillet"), base, np.eye(3))
    origin = base + [0, 0, 0.004]
    plate = pose(stage, "dining")[0] + [0.236, -0.127, 0.009]

    vessel = Mesh(stage, "Bowl", *dish(), 0.275)
    turner = Mesh(stage, "Ash", *spatula(), 0.47, 0.08)
    liquid = Oil(stage, static["pan"][:, :2])
    film_shader = S.Shader(stage.GetPrimAtPath("/World/film_coat/shader"))
    film_shader.GetInput("diffuseColor").Set((0.025, 0.023, 0.019))
    film_shader.GetInput("roughness").Set(0.238)
    pour, jet = stream(stage)
    flecks = Flecks(stage, static["pan"][:, :2])
    actors = []
    for i in range(N):
        o = Piece(i, static, closed="offset_m" in data)
        actors.append((o, Mesh(stage, "Veg" + str(i), o.v, o.t, o.c)))
    eye = G.Camera.Define(stage, "/World/cameras/Mix")
    eye.CreateHorizontalApertureAttr(36.0)
    eye.CreateVerticalApertureAttr(20.25)
    eye.CreateFocalLengthAttr(56.0)
    eye.CreateClippingRangeAttr((0.018, 8.0))
    eye.AddTranslateOp()
    eye.AddOrientOp()
    rp = rep.create.render_product(str(eye.GetPath()), (1152, 648))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(rp)
    anchors = np.zeros((N, 42, 3))
    cuts = edit()
    ids = [
        i
        for i, (s, k) in enumerate(cuts)
        if i < len(data["tool"]) and (not test or k == round(SHOTS[s][0] / DT) + 19)
    ]
    last = -1
    try:
        for j in ids:
            s, k = cuts[j]
            t = k * DT
            start, end, _, mode = SHOTS[s]
            plated = mode in ("plate", "hero", "reserve")
            O = plate if plated else origin
            pos, Q = view(mode, t, (t - start) / (end - start))
            _pose(eye.GetPrim(), O + pos, Q)
            d = {key: a[j] for key, a in data.items()}
            vessel.pose.set(plate if plated else None)
            prim(stage, "skillet").GetAttribute("visibility").Set(
                "invisible" if plated else "inherited"
            )
            tip, R = tool_pose(d["tip"])
            turner.pose.set(O + tip if d["tool"] and not plated else None, R)
            liquid.apply(d["oil"] + d["water"])
            # Absorption of the stock gives a warmer liquid than the oil.
            stock = np.clip(d["water"].max() / 0.0009, 0.0, 1.0)
            film_shader.GetInput("diffuseColor").Set(
                tuple(
                    (
                        np.array([0.025, 0.023, 0.019])
                        + stock * np.array([0.053, 0.019, 0.001])
                    ).tolist()
                )
            )
            film_shader.GetInput("roughness").Set(float(0.238 - 0.097 * stock))
            anchors.fill(0)
            for i, (o, mesh) in enumerate(actors):
                if d["where"][i] != (1 if mode == "reserve" else 2 if plated else 0):
                    mesh.pose.set(None)
                    anchors[i, :, 2] = -0.5
                    continue
                v, c, rough = o.evaluate(d)
                p = d["pos"][i] - (bowl if plated else np.zeros(3))
                R = d["rot"][i]
                mesh.pose.set(O + p, R)
                mesh.update(v, c, rough)
                anchors[i] = p + (v[o.dots] + o.n[o.dots] * 0.00021) @ R.T
            if plated:
                d["season"] = np.zeros_like(d["season"])
            flecks.apply(O, d, anchors, t)
            if t < 1 or 702 <= t < 704:
                h = t if t < 1 else t - 702
                v = jet.copy()
                v[:, :2] *= (0.0023 if t < 1 else 0.0036) * (1 + 0.08 * np.sin(34 * h))
                v[:, :2] += [0.038 * np.cos(h * 3.2), 0.044 * np.sin(h * 3.2)]
                v[:, 0] -= 0.095 * v[:, 2] ** 2
                v[:, 1] += 0.079 * v[:, 2]
                v[:, 2] *= 0.32
                pour.pose.set(O)
                pour.update(v, np.tile([0.24, 0.133, 0.017], (len(v), 1)), 0.12)
            else:
                pour.pose.set(None)
            for _ in range(2 if last != s else 1):
                rep.orchestrator.step(
                    rt_subframes=6 if last != s else 2,
                    delta_time=0,
                    pause_timeline=True,
                )
            frame = rgb.get_data()[:, :, :3]
            assert frame.mean() > 5
            Image.fromarray(frame).save(dest / f"{j:04}.jpg", quality=96, subsampling=0)
            if s != last:
                print("COOK mix", s, k, flush=True)
            last = s
    finally:
        rgb.detach(rp)
        rp.destroy()
