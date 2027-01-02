from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,Sdf,Gf
from spec import *
def place(prim,pos):
    x=UsdGeom.Xformable(prim)
    ops=x.GetOrderedXformOps()
    tr=next((o for o in ops if o.GetOpType()==UsdGeom.XformOp.TypeTranslate),None)
    (tr or x.AddTranslateOp()).Set(Gf.Vec3d(*pos))
def box(s,path,xyz,size,collision=True):
    b=UsdGeom.Cube.Define(s,path)
    b.CreateSizeAttr(1)
    b.AddTranslateOp().Set(Gf.Vec3d(*xyz));b.AddScaleOp().Set(Gf.Vec3f(*size))
    if collision:UsdPhysics.CollisionAPI.Apply(b.GetPrim())
    return b.GetPrim()
def build(out):
    scene=(REFS/'runtime/scenes/kitchen_02/scene.usda').resolve()
    s=Usd.Stage.CreateNew(str(out))
    s.GetRootLayer().subLayerPaths=[str(scene)]
    UsdGeom.SetStageMetersPerUnit(s,1.);UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
    s.SetDefaultPrim(s.GetPrimAtPath("/World"))
    # Keep the hob and overhead kitchen lighting. Light the side gauges with a
    # high cross-light at the same physical workstation.
    from pxr import UsdLux
    for name in ('hallwash','port','soffit','cutout','spill','trim'):
        s.GetPrimAtPath('/World/'+name).SetActive(False)
    # Broad window light from above the parked covers, with the lower edge
    # above both sightlines. Skylight enters the open pots from overhead.
    for name,eye,width,height,power in [
            ('north',(-.87,-2.09,1.92),1.55,1.10,4400.),
            ('softbox',(.41,-1.16,2.40),1.32,.92,2350.)]:
        light=UsdLux.RectLight.Get(s,'/World/'+name)
        light.CreateWidthAttr(width)
        light.CreateHeightAttr(height)
        light.CreateIntensityAttr(power)
        light.CreateColorAttr(Gf.Vec3f(1.,.974,.936) if name=='north' else Gf.Vec3f(.91,.96,1.))
        light.ClearXformOpOrder()
        light.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(0,-.92,.95),Gf.Vec3d(0,0,1)).GetInverse())
    for body,asset in [('ia','steam_insert0'),('ib','steam_insert1'),('jug','glass_jug')]:
        parent=PATH[body].rsplit('/',1)[0]
        s.DefinePrim(parent,'Xform').GetReferences().AddReference(str(REFS/'runtime/assets'/('en_02p_'+asset)/'model.usdc'))
    bench=box(s,'/World/Prep/Board',(0,-1.025,TOP-.018),(1.39,.59,.036))
    for x in (-.62,.62):
        for y in (-1.24,-.82):
            box(s,f'/World/Prep/Leg{int(x>0)}{int(y> -1)}',(x,y,(TOP-.036)/2),(.038,.038,TOP-.036))
    from metal import workpieces
    workpieces(s,box)
    for p in list(s.Traverse()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()) not in PATH.values():
            UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
        if p.IsA(UsdPhysics.Joint):
            p.SetActive(False)
    for k,path in PATH.items():
        p=s.GetPrimAtPath(path)
        place(p,HOME[k])
        m=UsdPhysics.MassAPI.Apply(p)
        m.CreateMassAttr(MASS[k])
        m.CreateCenterOfMassAttr(Gf.Vec3f(0,0,COM[k]))
        r=R.get(k,R['a'] if k.endswith('a') else R['b'])
        m.CreateDiagonalInertiaAttr(Gf.Vec3f(*[MASS[k]*r*r*f for f in (.38,.38,.52)]))
        m.CreatePrincipalAxesAttr(Gf.Quatf(1.))
    scene=next((p for p in s.Traverse() if p.IsA(UsdPhysics.Scene)),None)
    if scene is None:scene=UsdPhysics.Scene.Define(s,'/World/Gravity').GetPrim()
    s.GetRootLayer().Save()

def prepare(s):
    from pxr import PhysxSchema
    for k,path in PATH.items():
        p=s.GetPrimAtPath(path)
        PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        b=PhysxSchema.PhysxRigidBodyAPI.Apply(p)
        b.CreateSleepThresholdAttr(0.)
        b.CreateSolverPositionIterationCountAttr(12)
        b.CreateSolverVelocityIterationCountAttr(4)
        for g in Usd.PrimRange(p):
            if g.HasAPI(UsdPhysics.CollisionAPI):
                c=PhysxSchema.PhysxCollisionAPI.Apply(g)
                c.CreateContactOffsetAttr(.00035);c.CreateRestOffsetAttr(0.)
    for g in Usd.PrimRange(s.GetPrimAtPath('/World/Prep')):
        if g.HasAPI(UsdPhysics.CollisionAPI):
            c=PhysxSchema.PhysxCollisionAPI.Apply(g)
            c.CreateContactOffsetAttr(.00035);c.CreateRestOffsetAttr(0.)
    scene=next(p for p in s.Traverse() if p.IsA(UsdPhysics.Scene))
    a=PhysxSchema.PhysxSceneAPI.Apply(scene)
    a.CreateTimeStepsPerSecondAttr(round(1/H));a.CreateEnableGPUDynamicsAttr(False);a.CreateBroadphaseTypeAttr('MBP')
