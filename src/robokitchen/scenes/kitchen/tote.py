"""Mobile base, tension-only handle reinforcement and compliant cloth panels.

The sole is the only extra collider. The stitched seam samples constrain
shape in the insert frame. The fabric remains PhysX cloth. Noncolliding grip masses share its motion.
"""

import numpy as np

ANGLE = 32.42
YAW = np.deg2rad(ANGLE)
AXES = np.array(
    [[np.cos(YAW), -np.sin(YAW), 0], [np.sin(YAW), np.cos(YAW), 0], [0, 0, 1.0]]
)
GRIPS = ("grip_front", "grip_back")


GROUPS = {
    "zucchini": [f"zucchini_{i:02d}" for i in range(12)] + ["squash_tip"],
    "lemon": ["lemon_00", "lemon_01"],
    **{
        n: [n]
        for n in (
            "apple_1",
            "banana",
            "hot_sauce",
            "cleaner",
            "red_cleaner",
            "juice",
            "pasta",
            "tissue",
            "can_0",
            "can_1",
            "can_2",
            "can_3",
        )
    },
}
PARTS = sum(GROUPS.values(), [])


def pull(points, previous, targets, limit, h):
    """Two independent, force-limited end effectors with loaded damping."""
    velocity = (points - previous) / h
    effort = 290 * (targets - points[:2]) - 5.2 * velocity[:2] - 17 * velocity[2]
    return effort * np.minimum(
        1.0,
        0.5 * limit / np.maximum(1.0e-8, np.linalg.norm(effort, axis=1, keepdims=True)),
    )


def topology(faces, tags):
    """Remove handles and order the unique open boundary of the bag."""
    from collections import Counter, defaultdict

    keep = np.isin(tags, [0, 3])
    faces = faces[keep[faces].all(axis=1)]
    edges = Counter(
        tuple(sorted((a, b))) for face in faces for a, b in zip(face, np.roll(face, -1))
    )
    adj = defaultdict(list)
    for (a, b), n in edges.items():
        if n == 1:
            adj[a].append(b)
            adj[b].append(a)
        elif n != 2:
            raise ValueError("Non-manifold tote")
    if not adj or any(len(v) != 2 for v in adj.values()):
        raise ValueError("Invalid tote boundary")
    loop = [min(adj)]
    while True:
        nxt = next(v for v in adj[loop[-1]] if len(loop) < 2 or v != loop[-2])
        if nxt == loop[0]:
            break
        loop.append(nxt)
    if len(loop) != len(adj):
        raise ValueError("Expected a single open mouth")
    rim = np.array(loop)
    cap = np.column_stack((rim, np.roll(rim, 1), np.full(len(rim), len(tags))))
    return rim, np.vstack([faces, cap])


def stitches(xyz, tags, faces):
    """Distribute stitches by rest distance instead of mesh numbering."""
    rim, _ = topology(faces, tags)
    arc = np.r_[
        0, np.cumsum(np.linalg.norm(np.diff(xyz[np.r_[rim, rim[0]]], axis=0), axis=1))
    ]
    ids = list(
        rim[
            np.searchsorted(arc[:-1], np.arange(14) * arc[-1] / 14).clip(
                0, len(rim) - 1
            )
        ]
    )
    # Anchor the floor near the corners and throughout the base. Leave
    # freedom between the two bands for local folds and compression.
    floor = np.flatnonzero(xyz[:, 2] < 0.004)
    web = np.setdiff1d(np.flatnonzero((tags == 3) & (xyz[:, 2] > 0.05)), rim)
    for pool, count in ((floor, 24), (web, 18)):
        dist = np.min(np.linalg.norm(xyz[pool, None, :] - xyz[ids], axis=2), axis=1)
        for _ in range(count):
            i = int(pool[dist.argmax()])
            ids.append(i)
            dist = np.minimum(dist, np.linalg.norm(xyz[pool] - xyz[i], axis=1))
    return np.array(ids)


def reinforce(stage, profile="webbing"):
    import omni.physx
    from pxr import Gf, Vt
    from pxr import UsdGeom as G
    from pxr import UsdPhysics as P

    root = stage.GetPrimAtPath("/World/tote")
    mesh = stage.GetPrimAtPath("/World/tote/sim_mesh")
    # Allow for fabric folds between simulation nodes.
    mesh.GetAttribute("physxCollision:contactOffset").Set(0.012)
    mesh.GetAttribute("physxCollision:restOffset").Set(0.0075)
    skin = next(p for p in root.GetChildren() if p.HasCustomDataKey("toteRegions"))
    if not omni.physx.get_physx_cooking_interface().cook_auto_deformable_body(
        "/World/tote"
    ):
        raise RuntimeError("Unable to cook the canvas tote")
    xyz = np.asarray(G.Mesh(mesh).GetPointsAttr().Get())
    rest = np.asarray(G.Mesh(skin).GetPointsAttr().Get())
    tags = np.asarray(skin.GetCustomDataByKey("toteRegions"))
    if (
        xyz.shape != rest.shape
        or len(tags) != len(rest)
        or not np.allclose(xyz, rest, atol=1.0e-6)
    ):
        raise ValueError("Cloth topology differs from the tagged kitchen_01 mesh")
    # The authored kitchen mesh is already rotated in its local coordinates.
    x = G.Xform.Define(stage, "/World/tote_insert")
    x.AddTranslateOp().Set(root.GetAttribute("xformOp:translate").Get())
    p = x.GetPrim()
    P.RigidBodyAPI.Apply(p)
    P.MassAPI.Apply(p).CreateMassAttr(0.18)
    base = G.Cube.Define(stage, "/World/tote_insert/sole")
    wide = profile in ("wide", "balanced", "webbing")
    base.AddTranslateOp().Set((0, 0, 0.001 if wide else 0.0005))
    base.AddRotateZOp().Set(ANGLE)
    base.AddScaleOp().Set((0.422, 0.264, 0.003) if wide else (0.29, 0.168, 0.002))
    base.CreateSizeAttr(1.0)
    base.MakeInvisible()
    P.CollisionAPI.Apply(base.GetPrim())
    P.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel().AddTarget(root.GetPath())
    # Keep the historical session adjustment only on the old packing revision.
    # The current room authors all support poses together in the USD reset layer.
    version = root.GetAttribute("packing:version").Get()
    if version is None:
        # Clear the apple and bottles before the first contact solve. Move all
        # linked sections together to preserve the authored joint offsets.
        for k in ["squash_tip"] + [f"zucchini_{i:02d}" for i in range(12)]:
            a = stage.GetPrimAtPath("/World/" + k).GetAttribute("xformOp:translate")
            a.Set(a.Get() + Gf.Vec3d(0, 0.015, 0.048))
        a = stage.GetPrimAtPath("/World/banana").GetAttribute("xformOp:translate")
        a.Set(a.Get() + Gf.Vec3d(-0.022, 0.035, 0.033))
    elif version != 1:
        raise ValueError(f"Unsupported packing version {version}")
    ids = np.flatnonzero((tags == 3) & (xyz[:, 2] > 0.05))[::12]
    ids = np.r_[ids, np.flatnonzero(xyz[:, 2] < 0.004)[::32]]
    if profile in ("balanced", "seams", "webbing"):
        ids = stitches(
            xyz,
            tags,
            np.asarray(G.Mesh(skin).GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
        )
    att = stage.DefinePrim("/World/insert_stitches", "OmniPhysicsVtxXformAttachment")
    att.GetRelationship("omniphysics:src0").SetTargets([mesh.GetPath()])
    att.GetRelationship("omniphysics:src1").SetTargets([p.GetPath()])
    att.GetAttribute("omniphysics:vtxIndicesSrc0").Set(ids.tolist())
    att.GetAttribute("omniphysics:localPositionsSrc1").Set(
        Vt.Vec3fArray.FromNumpy(xyz[ids].astype("f"))
    )
    if profile == "webbing":
        # Effective mass distribution of the base and reinforced seams.
        # Estimates in insert coordinates, not measured canvas properties.
        from pxr import PhysxSchema as Physx

        mass = P.MassAPI(p)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0.11))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.008, 0.010, 0.005))
        dynamics = Physx.PhysxRigidBodyAPI.Apply(p)
        dynamics.CreateAngularDampingAttr(3.0)
        dynamics.CreateSolverPositionIterationCountAttr(32)
        dynamics.CreateSolverVelocityIterationCountAttr(4)
        clips(stage, rest, tags, GRIPS, reinforced=True, visible=False)
    return skin


def clips(stage, rest, tags, names, reinforced=False, visible=True):
    """Attach free, force-driven test masses to the tagged ends of the straps."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt

    origin = stage.GetPrimAtPath("/World/tote").GetAttribute("xformOp:translate").Get()
    for tag, name in zip((-2, 2), names):
        ids = np.flatnonzero(tags == tag)
        if not len(ids):
            raise ValueError("Handle patch missing")
        center = rest[ids].mean(0)
        clip = UsdGeom.Sphere.Define(stage, "/World/" + name)
        clip.AddTranslateOp().Set(origin + Gf.Vec3d(*map(float, center)))
        clip.CreateRadiusAttr(0.014)
        clip.CreateDisplayColorAttr([(0.98, 0.32, 0.065)])
        prim = clip.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(0.055)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.000012))
        rig = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        if reinforced:
            tie(stage, tag, prim)
        if not visible:
            clip.MakeInvisible()
        rig.CreateMaxLinearVelocityAttr(0.6)
        rig.CreateAngularDampingAttr(4.0)
        link = stage.DefinePrim("/World/pinch_" + name, "OmniPhysicsVtxXformAttachment")
        link.GetRelationship("omniphysics:src0").SetTargets(["/World/tote/sim_mesh"])
        link.GetRelationship("omniphysics:src1").SetTargets([prim.GetPath()])
        link.GetAttribute("omniphysics:vtxIndicesSrc0").Set(ids.tolist())
        link.GetAttribute("omniphysics:localPositionsSrc1").Set(
            Vt.Vec3fArray.FromNumpy((rest[ids] - center).astype("f"))
        )


def tie(stage, tag, prim):
    """Two unilateral strap lengths per grip. Shoulder positions are in the
    insert frame, near the measured mesh-to-web joins on each side.
    """
    from pxr import Gf
    from pxr import UsdPhysics as P

    for i, x in enumerate((-0.042, 0.122) if tag == -2 else (-0.106, 0.06)):
        center = Gf.Vec3f(
            *map(float, AXES @ np.array([x, (-0.128 if tag < 0 else 0.128), 0.337]))
        )
        joint = P.DistanceJoint.Define(stage, f"/World/tension_{prim.GetName()}_{i}")
        joint.CreateBody0Rel().SetTargets(["/World/tote_insert"])
        joint.CreateBody1Rel().SetTargets([prim.GetPath()])
        joint.CreateLocalPos0Attr(center)
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateMaxDistanceAttr(0.215)
        joint.CreateMinDistanceAttr(-1.0)


def intersect(skin, eye, direction, limit, *, region=False):
    """Test the visible cloth triangles on mouse-down, including soft handles.

    Scene queries can skip deformable meshes. A closer shelf or product
    still wins. Return depth in metres along the normalized camera ray.
    """
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(skin)
    x = np.asarray(mesh.GetPointsAttr().Get())
    tr = np.array(mesh.ComputeLocalToWorldTransform(0))
    world = x @ tr[:3, :3] + tr[3, :3]
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    a, b, c = world[faces.T]
    ab, ac = b - a, c - a
    h = np.cross(direction, ac)
    dot = lambda l, r: np.einsum("ij,ij->i", l, r)
    det = dot(ab, h)
    inv = np.divide(1.0, det, where=np.abs(det) > 1.0e-12, out=np.zeros_like(det))
    s = eye - a
    u = inv * dot(s, h)
    q = np.cross(s, ab)
    v = inv * (q @ direction)
    t = inv * dot(ac, q)
    mask = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < limit)
    if mask.any():
        idx = int(np.argmin(np.where(mask, t, np.inf)))
        if region:
            tags = np.asarray(skin.GetCustomDataByKey("toteRegions"))
            tag = int(np.median(tags[faces[idx]]))
            return float(t[idx]), tag if abs(tag) in (1, 2) else 0
        return float(t[idx])
