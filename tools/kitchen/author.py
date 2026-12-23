"""Geometry authoring for the live kitchen. Dimensions are millimetres."""

from pathlib import Path
import math
import numpy as np
from pxr import Usd, UsdGeom as G, UsdShade as Sh, UsdPhysics as P, Gf, Vt, Sdf


def v(x):
    return Gf.Vec3d(*[float(a) * 0.001 for a in x])


def quat(deg):
    return Gf.Rotation(Gf.Vec3d.ZAxis(), deg).GetQuat()


def prim(path):
    return stage.GetPrimAtPath("/World/" + path)


def start(dest):
    global stage, root, stage_file, materials, cache, source
    root = Path(dest).resolve()
    stage_file = root / "scenes/kitchen_01/layers/furnished.usdc"
    stage_file.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(stage_file))
    stage.GetRootLayer().subLayerPaths = ["./clearance.usda"]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    G.SetStageUpAxis(stage, "Z")
    G.SetStageMetersPerUnit(stage, 1)
    materials = {}
    cache = G.BBoxCache(
        Usd.TimeCode.Default(),
        ["default", "render", "proxy"],
        useExtentsHint=False,
        ignoreVisibility=True,
    )
    source = stage.Flatten()
    for name, color, met, rgh in [
        ("inox", "b9bcc0", 0.89, 0.30),
        ("chrome", "dedddc", 0.98, 0.14),
        ("ceramic", "fbf8ef", 0, 0.24),
        ("chalk", "e9e3d9", 0, 0.65),
        ("coffee", "44332b", 0.16, 0.31),
        ("obsidian", "202120", 0.13, 0.29),
        ("ink", "1b2426", 0.27, 0.46),
        ("brass", "c2975e", 0.79, 0.27),
        ("sage", "77988b", 0.24, 0.35),
        ("cranberry", "882d35", 0, 0.42),
        ("blue", "234059", 0.28, 0.25),
        ("putty", "c7bbae", 0, 0.58),
        ("teal", "10514b", 0.1, 0.31),
        ("peach", "d59864", 0.04, 0.5),
        ("leaf", "446438", 0, 0.53),
        ("olive", "758451", 0, 0.55),
        ("charcoal", "36332e", 0.51, 0.36),
    ]:
        material(name, color, met, rgh)
    material("glazing", "accac7", 0.12, 0.09, 0.16)
    material("frost", "add8e3", 0.12, 0.26, 0.30)
    material("daylight", "dae9e7", emission=(0.73, 0.89, 1.03))
    material("opal", "fff5dd", emission=(1.8, 1.5, 1.2))
    material("lcd", "7dcac0", emission=(0.17, 0.56, 0.49))


def material(
    name, color="ffffff", metal=0, rough=0.4, opacity=1, texture=None, emission=None
):
    path = "/World/Finish/" + name
    m = Sh.Material.Define(stage, path)
    sh = Sh.Shader.Define(stage, path + "/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    t = Sdf.ValueTypeNames
    rgb = Gf.Vec3f(*[(int(color[i : i + 2], 16) / 255.0) ** 2.2 for i in (0, 2, 4)])
    sh.CreateInput("diffuseColor", t.Color3f).Set(rgb)
    sh.CreateInput("metallic", t.Float).Set(metal)
    sh.CreateInput("roughness", t.Float).Set(rough)
    if opacity < 1:
        sh.CreateInput("opacity", t.Float).Set(opacity)
    if emission:
        sh.CreateInput("emissiveColor", t.Color3f).Set(Gf.Vec3f(*emission))
    if texture:
        st = Sh.Shader.Define(stage, path + "/reader")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", t.String).Set("st")
        st.CreateOutput("result", t.Float2)
        tex = Sh.Shader.Define(stage, path + "/albedo")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", t.Asset).Set(Sdf.AssetPath("../../../" + texture))
        tex.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
        tex.CreateInput("st", t.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", t.Float3)
        sh.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    materials[name] = m


def bind(p, mat, collider=False):
    if mat:
        Sh.MaterialBindingAPI.Apply(p).Bind(materials[mat])
    else:
        G.Imageable(p).MakeInvisible()
    if collider:
        P.CollisionAPI.Apply(p)
        if p.IsA(G.Mesh):
            P.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
    return p


def path(parent, name):
    return parent.GetPath().AppendChild(name)


def group(parent, name, xyz=(0, 0, 0), turn=0):
    a = G.Xform.Define(stage, path(parent, name) if parent else "/World/" + name)
    a.AddTranslateOp().Set(v(xyz))
    a.AddOrientOp().Set(Gf.Quatf(quat(float(turn))))
    return a.GetPrim()


def rigid(p, mass):
    P.RigidBodyAPI.Apply(p).CreateRigidBodyEnabledAttr(True)
    P.MassAPI.Apply(p).CreateMassAttr(float(mass))
    for k, value in [("angularDamping", 1.1), ("linearDamping", 0.15)]:
        p.CreateAttribute(
            "physxRigidBody:" + k, Sdf.ValueTypeNames.Float, custom=False
        ).Set(value)
    schemas = list(p.GetAppliedSchemas())
    if "PhysxRigidBodyAPI" not in schemas:
        p.AddAppliedSchema("PhysxRigidBodyAPI")
    return p


def cube(parent, name, center, size, mat, collider=False):
    o = G.Cube.Define(stage, path(parent, name))
    o.CreateSizeAttr(1)
    o.AddTranslateOp().Set(v(center))
    o.AddScaleOp().Set(Gf.Vec3f(v(size)))
    return bind(o.GetPrim(), mat, collider)


def cyl(parent, name, center, r, h, mat, axis="Z", collider=False):
    o = G.Cylinder.Define(stage, path(parent, name))
    o.CreateAxisAttr(axis)
    o.CreateRadiusAttr(float(r) / 1000)
    o.CreateHeightAttr(float(h) / 1000)
    o.AddTranslateOp().Set(v(center))
    return bind(o.GetPrim(), mat, collider)


def line(parent, name, a, b, r, mat, collider=False):
    a = np.array(a, float)
    b = np.array(b, float)
    obj = cyl(
        parent, name, (a + b) / 2, r, np.linalg.norm(b - a), mat, collider=collider
    )
    G.Xformable(obj).AddOrientOp().Set(
        Gf.Quatf(Gf.Rotation(Gf.Vec3d.ZAxis(), Gf.Vec3d(*map(float, b - a))).GetQuat())
    )
    return obj


def mesh(parent, name, vertices, faces, mat, uv=None, collider=False, smooth=False):
    g = G.Mesh.Define(stage, path(parent, name))
    xyz = np.array(vertices, dtype="f").reshape(-1, 3) * 0.001
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz))
    g.CreateFaceVertexCountsAttr([len(f) for f in faces])
    g.CreateFaceVertexIndicesAttr([int(x) for f in faces for x in f])
    g.CreateSubdivisionSchemeAttr("none")
    g.CreateDoubleSidedAttr(True)
    g.CreateExtentAttr(G.PointBased.ComputeExtent(g.GetPointsAttr().Get()))
    if uv is not None:
        G.PrimvarsAPI(g).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        ).Set(Vt.Vec2fArray.FromNumpy(np.array(uv, dtype="f").reshape(-1, 2)))
    if smooth:
        norms = np.zeros_like(xyz)
        for f in faces:
            a, b, c = xyz[f[0]], xyz[f[1]], xyz[f[-1]]
            n = np.cross(b - a, c - a)
            norms[list(f)] += n / (1.0e-20 + np.linalg.norm(n))
        norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1.0e-16)
        g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(norms))
        g.SetNormalsInterpolation("vertex")
    return bind(g.GetPrim(), mat, collider)


def loft(parent, name, rings, mat, collider=False, smooth=True):
    n = len(rings[0])
    m = len(rings)
    faces = [list(reversed(range(n))), list(range((m - 1) * n, m * n))]
    for j in range(m - 1):
        for i in range(n):
            a = j * n + i
            b = j * n + (i + 1) % n
            faces.append((a, b, b + n, a + n))
    return mesh(
        parent,
        name,
        np.array(rings).reshape(-1, 3),
        faces,
        mat,
        collider=collider,
        smooth=smooth,
    )


def box(parent, name, center, size, r, mat, collider=False):
    hx, hy, hz = np.array(size) / 2
    r = min(r, hx * 0.99, hy * 0.99)
    b = min(r * 0.45, hz * 0.68)
    t = np.concatenate([np.linspace(0, np.pi / 2, 6) + i * np.pi / 2 for i in range(4)])
    x = (hx - r) * np.repeat([1, -1, -1, 1], 6)
    y = (hy - r) * np.repeat([1, 1, -1, -1], 6)
    rings = []
    for z, rad in [
        (-hz, r - b),
        (-hz + b * 0.3, r - b * 0.27),
        (-hz + b, r),
        (hz - b, r),
        (hz - b * 0.3, r - b * 0.27),
        (hz, r - b),
    ]:
        rings.append(
            np.column_stack((x + rad * np.cos(t), y + rad * np.sin(t), t * 0 + z))
            + center
        )
    return loft(parent, name, rings, mat, collider)


def turned(parent, name, section, mat, xy=(0, 0), n=48):
    t = np.arange(n) * math.tau / n
    return loft(
        parent,
        name,
        [
            np.stack([r * np.cos(t) + xy[0], r * np.sin(t) + xy[1], z + t * 0], -1)
            for z, r in section
        ],
        mat,
    )


def plane(parent, name, c, u, w, mat):
    c, u, w = map(np.asarray, (c, u, w))
    return mesh(
        parent,
        name,
        [c - u / 2 - w / 2, c + u / 2 - w / 2, c + u / 2 + w / 2, c - u / 2 + w / 2],
        [(0, 1, 2, 3)],
        mat,
        [(0, 0), (1, 0), (1, 1), (0, 1)],
    )


def wrap(parent, name, r, z, h, mat, xy=(0, 0), angle=0, arc=2 * math.pi - 0.002):
    t = np.linspace(-arc / 2, arc / 2, 81) + math.radians(angle)
    xyz = [
        (xy[0] + r * math.sin(a), xy[1] - r * math.cos(a), z + h * (j - 0.5))
        for a in t
        for j in (0, 1)
    ]
    return mesh(
        parent,
        name,
        xyz,
        [(i, i + 2, i + 3, i + 1) for i in range(0, 160, 2)],
        mat,
        [(i / 80, j) for i in range(81) for j in (0, 1)],
    )


def remove(parent, low, high):
    for p in list(parent.GetChildren()):
        n = p.GetName().split("_")[-1]
        if n.isnumeric() and low <= int(n) <= high:
            p.SetActive(False)


def slider(parent, axis, end):
    j = P.PrismaticJoint.Define(stage, path(parent, "slide"))
    j.CreateAxisAttr(axis)
    j.CreateLowerLimitAttr(min(end, 0))
    j.CreateUpperLimitAttr(max(0, end))
    j.CreateBody1Rel().SetTargets([parent.GetPath()])
    j.CreateLocalPos0Attr(Gf.Vec3f(parent.GetAttribute("xformOp:translate").Get()))
    d = P.DriveAPI.Apply(j.GetPrim(), "linear")
    d.CreateDampingAttr(12)
    d.CreateStiffnessAttr(0)
    d.CreateMaxForceAttr(38)
