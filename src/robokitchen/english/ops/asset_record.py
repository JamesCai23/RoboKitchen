"""Read-only session asset calibration. USD-authored masses are model inputs."""
from pxr import Usd,UsdGeom as G,UsdPhysics as P
import hashlib,json
import numpy as np

def _dim(g):
    if g.IsA(G.Cylinder):
        return dict(radius_m=G.Cylinder(g).GetRadiusAttr().Get(),height_m=G.Cylinder(g).GetHeightAttr().Get(),
                    axis=G.Cylinder(g).GetAxisAttr().Get())
    if g.IsA(G.Cube):return dict(size=G.Cube(g).GetSizeAttr().Get())
    if g.IsA(G.Sphere):return dict(radius_m=G.Sphere(g).GetRadiusAttr().Get())
    if g.IsA(G.Mesh):
        data=G.Mesh(g)
        return dict(vertices=len(data.GetPointsAttr().Get() or []),
                    collision_mode=P.MeshCollisionAPI(g).GetApproximationAttr().Get() if g.HasAPI(P.MeshCollisionAPI) else 'triangles')
    return {}

def describe(stage,names):
    by_name={}
    xform=G.XformCache(Usd.TimeCode.Default())
    bounds=G.BBoxCache(Usd.TimeCode.Default(),['default','render','guide','proxy'],False,True)
    if abs(G.GetStageMetersPerUnit(stage)-1.)>1.e-6:raise ValueError('expected SI scene')
    for n in names:
        root=stage.GetPrimAtPath('/World/'+n)
        if not root:raise ValueError('missing actor '+n)
        mass=0.
        if root.HasAPI(P.MassAPI):mass=P.MassAPI(root).GetMassAttr().Get() or 0.
        colliders=[]
        seams=[]
        for g in Usd.PrimRange(root):
            if g!=root and g.HasAPI(P.RigidBodyAPI):continue
            if g.IsA(P.Joint):
                joint=P.Joint(g)
                seams.append(dict(name=g.GetName(),actors=[str(t) for rel in [joint.GetBody0Rel(),joint.GetBody1Rel()] for t in rel.GetTargets()],
                         break_N=finite(joint.GetBreakForceAttr()),break_Nm=finite(joint.GetBreakTorqueAttr())))
            if not g.HasAPI(P.CollisionAPI) or P.CollisionAPI(g).GetCollisionEnabledAttr().Get() is False:continue
            local=xform.ComputeRelativeTransform(g,root)[0] if g!=root else np.identity(4)
            b=bounds.ComputeUntransformedBound(g).ComputeAlignedRange()
            colliders.append(dict(path=str(g.GetPath()),type=g.GetTypeName(),
                        to_body_row_matrix=np.asarray(local).tolist(),**_dim(g),
                        min_m=None if b.IsEmpty() else list(b.GetMin()),max_m=None if b.IsEmpty() else list(b.GetMax())))
        by_name[n]=dict(usd_mass_g=mass*1000 if mass>0. else None,model_kg_source='USD mass' if mass>0. else 'static or inferred',
                  reset_transform_row_matrix=np.array(xform.GetLocalToWorldTransform(root)).tolist(),colliders=colliders,joints=seams)
    return dict(schema='ops.asset_geometry.1',axes='USD row vectors. Collision extents are in primitive space before to_body_row_matrix.',
                mass_note='Authored SI parameter, not an independent weighing. Null denotes inferred mass or fixed support.',
                actors=by_name)

def finite(attr):
    x=attr.Get()
    return float(x) if x is not None and np.isfinite(x) else None
