"""Author a dynamic metric body in the caller's editable USD layer."""
from pxr import Gf, UsdGeom, UsdPhysics

from .mesh import _hull, _mesh, _quat


def body(s, name, p, q, kg, clouds, visible=None):
    path = "/World/" + name
    root = UsdGeom.Xform.Define(s, path)
    root.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    root.AddOrientOp().Set(_quat(q))
    actor = root.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(actor).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(actor).CreateMassAttr(float(kg))
    if visible is not None:
        _mesh(s, path + "/surface", *visible, True)
    for i, points in enumerate(clouds):
        mesh = _mesh(s, f"{path}/shape_{i}", *_hull(points), False)
        collider = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(collider).CreateApproximationAttr("convexHull")
    return actor
