"""Project helper extracted from services/bodies.py."""
from contextlib import contextmanager
import math

@contextmanager
def scene_hook(builder,independent=True,*,substeps=None):
    # Guarded worker runs one setup at a time and owns the stage. The original
    # class method is restored before setup returns control to the caller.
    if builder is None:
        yield
        return
    from robokitchen.backends.isaacsim.galley import Station
    if not independent:
        from robokitchen.backends.isaacsim.arm import ArmKitchen
        Station=ArmKitchen
    original = Station.prepare
    def prepare(k,stage):
        assert stage.GetEditTarget().GetLayer()==stage.GetSessionLayer()
        if substeps is not None:
            # The station reset assigns two before every prepare(). Use four
            # here for the designated pepper trial only, including settling.
            if not independent or k.substeps!=2 or substeps!=4:
                raise ValueError('Unexpected native integration rate')
            k.substeps=substeps
        if not independent:
            builder(stage)
        original(k,stage)
        if independent:
            builder(stage)
    try:
        Station.prepare=prepare
        yield
    finally:
        Station.prepare=original

def body(stage,name,p,mass=None):
    from pxr import Gf,UsdGeom,UsdPhysics as P
    node=UsdGeom.Xform.Define(stage,'/World/'+name)
    node.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
    node.AddOrientOp().Set(Gf.Quatf(1))
    prim=node.GetPrim()
    rb=P.RigidBodyAPI.Apply(prim)
    rb.CreateRigidBodyEnabledAttr(True)
    rb.CreateKinematicEnabledAttr(mass is None)
    if mass is not None:
        P.MassAPI.Apply(prim).CreateMassAttr(float(mass))
    return prim

def report(prim):
    from pxr import PhysxSchema as X
    X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    rb=X.PhysxRigidBodyAPI.Apply(prim)
    rb.CreateSleepThresholdAttr(0.)
    rb.CreateSolverPositionIterationCountAttr(24)

def shape(stage,root,name,p,size,colour,angle=0.,contact=True,alpha=1.):
    from pxr import Gf,UsdGeom as G,UsdPhysics as P
    path=root.GetPath().AppendChild(name)
    if len(size)==2:
        part=G.Cylinder.Define(stage,path)
        part.CreateRadiusAttr(size[0])
        part.CreateHeightAttr(size[1])
    else:
        part=G.Cube.Define(stage,path)
        part.CreateSizeAttr(1.)
    part.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
    if angle:
        part.AddRotateZOp().Set(math.degrees(angle))
    if len(size)==3:
        part.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
    if colour is not None:
        part.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
        if alpha<1:
            part.CreateDisplayOpacityAttr([alpha])
    else:
        part.MakeInvisible()
    if contact:
        P.CollisionAPI.Apply(part.GetPrim()).CreateCollisionEnabledAttr(True)
    return part

def wall(stage,root,r,z0,z1,thick,colour,n=36,alpha=1.,contact=True,prefix="rim"):
    length=2*(r+thick/2)*math.tan(math.pi/n)
    for i in range(n):
        u=2*i*math.pi/n
        shape(stage,root,prefix+'%02d'%i,((r+thick/2)*math.cos(u),(r+thick/2)*math.sin(u),(z0+z1)/2),
              (thick,length,z1-z0),colour,angle=u,alpha=alpha,contact=contact)
