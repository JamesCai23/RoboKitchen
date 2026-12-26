"""Compose an isolated contact scene in a session layer. Keep the source USD read-only."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdShade
from pxr import UsdGeom as G
from pxr import UsdPhysics as P
from scipy.spatial.transform import Rotation as Rot

from robokitchen.backends.isaacsim.mesh import _hull, _mesh, _quat
from robokitchen.behaviors.appliances.stove import prim
from robokitchen.demos.skillet_mix import NZ, N
from robokitchen.demos.skillet_mix.turner import hulls

from .geometry import fungus_mesh, spatula, squash_mesh, tool_pose


def set_pose(s, k, p, R):
    b = prim(s, k)
    b.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, p)))
    x, y, z, w = Rot.from_matrix(R).as_quat()
    b.GetAttribute("xformOp:orient").Set(
        Gf.Quatf(float(w), float(x), float(y), float(z))
    )


def isolated(stage):
    s = Usd.Stage.Open(
        stage.GetRootLayer(), Sdf.Layer.CreateAnonymous("turner-session.usda")
    )
    s.SetEditTarget(s.GetSessionLayer())
    for p in s.GetPrimAtPath("/World").GetChildren():
        if p.GetName() not in ("physics", "skillet", "looks"):
            p.SetActive(False)
    set_pose(s, "skillet", [0.0, 0.0, -0.004], np.eye(3))
    P.RigidBodyAPI.Apply(prim(s, "skillet")).CreateKinematicEnabledAttr(True)
    return s


def body(s, name, p, q, kg, clouds, visible=None):
    path = "/World/" + name
    root = G.Xform.Define(s, path)
    root.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    root.AddOrientOp().Set(_quat(q))
    obj = root.GetPrim()
    P.RigidBodyAPI.Apply(obj).CreateRigidBodyEnabledAttr(True)
    P.MassAPI.Apply(obj).CreateMassAttr(float(kg))
    if visible is not None:
        _mesh(s, path + "/surface", *visible, True)
    for i, cloud in enumerate(clouds):
        geo = _mesh(s, path + f"/shape_{i}", *_hull(cloud), False)
        P.CollisionAPI.Apply(geo.GetPrim()).CreateCollisionEnabledAttr(True)
        P.MeshCollisionAPI.Apply(geo.GetPrim()).CreateApproximationAttr("convexHull")
    return obj


def compose(stage, d, lift):
    from pxr import PhysxSchema as X

    s = isolated(stage)
    mat = UsdShade.Material.Define(s, "/World/Friction")
    surf = P.MaterialAPI.Apply(mat.GetPrim())
    surf.CreateStaticFrictionAttr(0.34)
    surf.CreateDynamicFrictionAttr(0.24)
    surf.CreateRestitutionAttr(0.0)
    for i in range(N):
        v = (squash_mesh() if i < NZ else fungus_mesh())[0]
        points = v * [d["r"][i], d["r"][i], d["h"][i]] * d["scale"][i]
        pieces = (
            [points] if i < NZ else [points[v[:, 2] >= -0.10], points[v[:, 2] < -0.10]]
        )
        body(
            s,
            "piece_" + str(i),
            d["pos"][i] + [0, 0, 0.001],
            d["rot"][i],
            d["mass"][i],
            pieces,
        )
    start, rot = tool_pose(d["tool"][d["window"][0]])
    tool = body(s, "turner", start + [0, 0, lift], rot, 0.058, hulls(), spatula()[:2])
    mass = P.MassAPI(tool)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.15, 0, 0.054))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.00011, 0.00079, 0.00074))
    X.PhysxContactReportAPI.Apply(tool).CreateThresholdAttr(0.0)
    for p in s.Traverse():
        if p.HasAPI(P.RigidBodyAPI) and p.GetName() != "skillet":
            rb = X.PhysxRigidBodyAPI.Apply(p)
            rb.CreateSolverPositionIterationCountAttr(16)
            rb.CreateSolverVelocityIterationCountAttr(4)
            rb.CreateEnableCCDAttr(True)
            rb.CreateMaxDepenetrationVelocityAttr(0.08)
            rb.CreateAngularDampingAttr(1.0)
        if p.HasAPI(P.CollisionAPI):
            shape = X.PhysxCollisionAPI.Apply(p)
            shape.CreateContactOffsetAttr(0.00025)
            shape.CreateRestOffsetAttr(0.0)
            if not str(p.GetPath()).startswith("/World/skillet/"):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(
                    mat, materialPurpose="physics"
                )
    X.PhysxSceneAPI.Apply(prim(s, "physics")).CreateEnableCCDAttr(True)
    return s


def batch_stage(stage, spec):
    """Session-only collision scene, including a separate holding/serving bowl."""
    from pxr import PhysxSchema as X

    from robokitchen.solvers.contact.batch import blade

    parked = np.c_[np.arange(N) * 0.065, np.ones(N), np.full(N, 0.20)]
    s = compose(
        stage,
        dict(
            r=spec.r,
            h=spec.h,
            mass=spec.mass,
            scale=np.ones((N, 3)),
            pos=parked,
            rot=np.tile(np.eye(3), (N, 1, 1)),
            tool=[blade(0, 0, 0.2, 0.5)],
            window=[0],
        ),
        0.0,
    )
    for i in range(N):
        food = prim(s, f"piece_{i}")
        X.PhysxContactReportAPI.Apply(food).CreateThresholdAttr(0.0)
        rb = X.PhysxRigidBodyAPI.Apply(food)
        rb.CreateSleepThresholdAttr(0.0)
        # Resolve e.g. a 1 mm overlap in a 300 Hz step. The older isolated
        # 80 mm/s cap cannot keep up with the advancing blade or gravity drops.
        rb.CreateMaxDepenetrationVelocityAttr(0.65)
        # Give each food its own material before setting per-body film feedback.
        mat = UsdShade.Material.Define(s, f"/World/FoodMaterial_{i}")
        surf = P.MaterialAPI.Apply(mat.GetPrim())
        surf.CreateStaticFrictionAttr(0.34)
        surf.CreateDynamicFrictionAttr(0.24)
        surf.CreateRestitutionAttr(0.0)
        for shape in food.GetChildren():
            if shape.HasAPI(P.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(shape).Bind(
                    mat, materialPurpose="physics"
                )
    X.PhysxRigidBodyAPI.Apply(prim(s, "turner")).CreateMaxDepenetrationVelocityAttr(
        0.65
    )
    angle = np.linspace(0.0, 2 * np.pi, 33)
    xy = np.c_[np.cos(angle), np.sin(angle)]
    hulls = [np.vstack([np.c_[xy[:-1] * 0.115, np.full(32, h)] for h in (-0.006, 0.0)])]
    for i in range(32):
        hulls.append(
            np.vstack(
                [
                    np.c_[xy[i : i + 2] * r, np.full(2, h)]
                    for r, h in (
                        (0.111, 0),
                        (0.143, 0.047),
                        (0.148, 0.047),
                        (0.116, -0.005),
                    )
                ]
            )
        )
    vessel = body(s, "HoldingVessel", spec.bowl, np.eye(3), 0.4, hulls)
    P.RigidBodyAPI.Apply(vessel).CreateKinematicEnabledAttr(True)
    return s
