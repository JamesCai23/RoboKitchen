"""A flamelet display for the authored gas rings. All coordinates in metres."""

import numpy as np
from pxr import Gf, Sdf, UsdLux, Vt
from pxr import UsdGeom as G
from pxr import UsdShade as U


def coating(stage, name, emission, alpha):
    path = "/World/Looks/" + name
    material = U.Material.Define(stage, path)
    shader = U.Shader.Define(stage, path + "/preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    for key, val in [
        ("diffuseColor", (0.001, 0.03, 0.08)),
        ("emissiveColor", emission),
    ]:
        shader.CreateInput(key, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*val))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(alpha)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


class Jets:
    def __init__(self, stage):
        n, k = 48, 7
        self.rings = []
        mats = [
            coating(stage, "gasCore", (0.035, 0.92, 3.85), 0.76),
            coating(stage, "gasSheath", (0.009, 0.11, 3.4), 0.26),
        ]
        row = np.arange(n * 4 * k).reshape(n, 4, k)
        nb = np.roll(row, -1, axis=2)
        idx = (
            np.stack([row[:, :-1], nb[:, :-1], nb[:, 1:], row[:, 1:]], -1)
            .astype("i")
            .ravel()
        )
        self.phi = (np.arange(n) + 0.5)[:, None, None] * (2 * np.pi / n)
        self.theta = np.arange(k)[None, None, :] * (2 * np.pi / k)
        self.axis = np.array([0, 0.25, 0.58, 1])[None, :, None]
        stove = stage.GetPrimAtPath("/World/range")
        for target in stove.GetRelationship("thermal:sites").GetTargets():
            path = str(target)
            root = stage.GetPrimAtPath(path)
            for p in root.GetChildren():
                if p.GetName().startswith("turned_"):
                    G.Imageable(p).MakeInvisible()
            arrays = []
            for j, mat in enumerate(mats):
                mesh = G.Mesh.Define(stage, path + f"/jet{j}")
                mesh.CreateSubdivisionSchemeAttr("none")
                mesh.CreateDoubleSidedAttr(True)
                mesh.CreateFaceVertexCountsAttr([4] * (idx.size // 4))
                mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(idx))
                mesh.CreateExtentAttr([(-0.103, -0.103, -0.02), (0.103, 0.103, 0.045)])
                U.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
                arrays.append(mesh.CreatePointsAttr(Vt.Vec3fArray(n * 4 * k)))
            light = UsdLux.SphereLight.Define(stage, path + "/glow")
            light.CreateRadiusAttr(0.035)
            light.CreateColorAttr(Gf.Vec3f(0.055, 0.25, 1.0))
            G.XformCommonAPI(light.GetPrim()).SetTranslate(Gf.Vec3d(0, 0, 0.012))
            self.rings.append(
                (
                    root.GetAttribute("visibility"),
                    arrays,
                    light.CreateIntensityAttr(0.0),
                )
            )

    def draw(self, system, vessels):
        f = system.fire
        t = system.elapsed
        for i, (visible, meshes, light) in enumerate(self.rings):
            strength = float(f["level"][i])
            visible.Set("inherited" if strength else "invisible")
            light.Set(2650 * strength)
            if not strength:
                continue
            phase = self.phi
            h = (f["jet_m"][i] + 0.009) * (
                1
                + 0.09 * np.sin(phase * 17 + t * 25)
                + 0.07 * np.cos(phase * 7 - t * 31 + i)
            )
            base = system.sites[i] + 0.071 * np.column_stack(
                [np.cos(phase.ravel()), np.sin(phase.ravel()), np.zeros(phase.size)]
            )
            limit = np.ones_like(phase)
            for center, basis, profile in vessels:
                # Clip the jets to the measured underside of each pan at the gas ports.
                site = (base - center) @ basis
                gap = profile(np.hypot(site[:, 0], site[:, 1])) - site[:, 2]
                clearance = np.where(gap >= -0.002, np.maximum(gap + 0.013, 0.0), 1.0)
                limit = np.minimum(limit, clearance[:, None, None])
            # Burner slots at z=.938. The four radial grate arms start at .955.
            in_rail = np.minimum(abs(np.sin(phase)), abs(np.cos(phase))) < 0.15
            limit = np.where(in_rail, np.minimum(limit, 0.015), limit)
            for j, attr in enumerate(meshes):
                rad = (
                    np.array([0.66, 1.0, 0.52, 0.015])[None, :, None]
                    * (0.0024 if j == 0 else 0.00395)
                    * (0.65 + 0.35 * strength)
                )
                height = h * self.axis * (0.60 if j == 0 else 1.0)
                offset = (
                    0.059
                    + np.minimum(self.axis * 4, 1) * 0.009
                    + height * 0.22
                    + np.maximum(height - limit, 0) * 0.22
                )
                x = offset * np.cos(phase) + rad * np.cos(self.theta + phase)
                y = offset * np.sin(phase) + rad * np.sin(self.theta + phase)
                z = -0.015 + np.minimum(height, limit) + np.zeros_like(x)
                points = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype("f")
                attr.Set(Vt.Vec3fArray.FromNumpy(points))
