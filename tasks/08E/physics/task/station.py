"""Assigned kitchen composition and reset, in metres."""
from pathlib import Path
import math
import numpy as np
from pxr import Usd, UsdGeom as G, UsdPhysics as P, Gf, Sdf, UsdShade

BOARDS = ('MeatBoard','HerbBoard')
BRUSHES = ('AmberBrush','TealBrush')
DISHES = ('ServingDish','TallGlass')
VALVES = ('WindowValve','IslandValve')
NAMES = BOARDS + BRUSHES + DISHES + VALVES
ASSETS = dict(zip(BOARDS+BRUSHES+('CleanRack',), ('meat_board','herb_board','amber_brush','teal_brush','clean_rack')))
PATH = {k:'/World/'+k for k in DISHES+VALVES}
PATH.update({k:'/World/'+k+'Set/'+k for k in ASSETS})
TIPS=np.array([[-1.44,-.772,1.1355],[.859,-1.506,1.1355]])
FLOOR=np.array([.703,.705])
HOME=dict(zip(BOARDS+BRUSHES+DISHES,[(-1.475,-.513,.7101),(-1.475,-.966,.7101),(.44,-1.52,.9261),(.53,-1.52,.9261),(.10,-1.46,.9141),(.30,-1.46,.9141)]))
RACK=(1.185,-1.51,.914)
DRY=((1.185,-1.775,.936),(1.185,-1.305,.936))
SLOT=(1.15,1.22)
MASS=np.array([.363,.363,.121,.121,.388,.223,.087,.087])
# Ware moments use the signed tetrahedral volume integrals of the supplied spun meshes.
COM=np.array([[0,0,0],[0,0,0],[0,0,.026],[0,0,.026],[0,0,.023395523],[0,0,.085560738]])
INERTIA=np.array([[.000541,.001592,.002122],[.000541,.001592,.002122],
                  [.000065,.000086,.000049],[.000065,.000086,.000049],
                  [.00125646,.00125646,.00228993],[.00064661,.00064661,.00020707]])
SUB=2
H=.05/SUB

def place(prim,pos):
    attr=prim.GetAttribute('xformOp:translate')
    if attr:attr.Set(Gf.Vec3d(*pos))
    else:G.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*pos))

def rod(stage,path,a,b,r,mat):
    a,b=np.array(a),np.array(b)
    length=np.linalg.norm(b-a)
    c=G.Cylinder.Define(stage,path)
    c.CreateRadiusAttr(r);c.CreateHeightAttr(float(length))
    c.AddTranslateOp().Set(Gf.Vec3d(*((a+b)/2)))
    rot=Gf.Rotation(Gf.Vec3d(0,0,1),Gf.Vec3d(*((b-a)/length)))
    c.AddOrientOp().Set(Gf.Quatf(rot.GetQuat()))
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    P.CollisionAPI.Apply(c.GetPrim())
    return c

def compose(filename,refs):
    """Compose the kitchen, contact solids and reset transforms in the supplied USD stage."""
    refs=Path(refs).resolve()/'runtime'
    s=Usd.Stage.CreateNew(str(filename))
    s.GetRootLayer().subLayerPaths=[str(refs/'scenes/kitchen_08/scene.usda')]
    G.SetStageUpAxis(s,G.Tokens.z);G.SetStageMetersPerUnit(s,1)
    for k,suffix in ASSETS.items():
        p=G.Xform.Define(s,'/World/'+k+'Set').GetPrim()
        p.GetReferences().AddReference(str(refs/'assets'/('en_08e_'+suffix)/'model.usdc'))
        place(s.GetPrimAtPath(PATH[k]),RACK if k=='CleanRack' else HOME[k])
    for k in DISHES:place(s.GetPrimAtPath(PATH[k]),HOME[k])
    for i,k in enumerate(NAMES[:6]):
        props=P.MassAPI.Apply(s.GetPrimAtPath(PATH[k]))
        props.CreateCenterOfMassAttr(Gf.Vec3f(*COM[i]))
        props.CreateDiagonalInertiaAttr(Gf.Vec3f(*INERTIA[i]))
        props.CreatePrincipalAxesAttr(Gf.Quatf(1.))
    for k in VALVES:
        s.GetPrimAtPath(PATH[k]).GetAttribute('xformOp:orient').Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0,0,1),-58).GetQuat()))
    for prim in s.Traverse():
        if prim.HasAPI(P.RigidBodyAPI) and str(prim.GetPath()) not in PATH.values():
            body=P.RigidBodyAPI(prim)
            if any(ch.IsA(P.Joint) for ch in prim.GetChildren()):
                body.CreateStartsAsleepAttr(True)
            else:body.CreateKinematicEnabledAttr(True)
    steel=UsdShade.Material.Define(s,'/World/DrainSteel')
    sh=UsdShade.Shader.Define(s,'/World/DrainSteel/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    for n,t,v in [('diffuseColor',Sdf.ValueTypeNames.Color3f,(.48,.49,.5)),('roughness',Sdf.ValueTypeNames.Float,.23),('metallic',Sdf.ValueTypeNames.Float,.95)]:
        sh.CreateInput(n,t).Set(v)
    steel.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    # Bent stainless rack rails and supports above the supplied pad.
    root=PATH['CleanRack']
    for i,x in enumerate([-.05,-.018,.02,.053]):
        for j,y in enumerate([-.075,.075]):
            rod(s,root+f'/Tine{i}_{j}',(x,y,.006),(x+.004,y,.086),.003,steel)
        rod(s,root+f'/Bend{i}',(x+.004,-.075,.086),(x+.004,.075,.086),.003,steel)
    for j,y in enumerate([-.051,.051]):
        rod(s,root+f'/SeatWire{j}',(-.081,y,.012),(.081,y,.012),.0035,steel)
    for j,x in enumerate([-.078,.078]):
        rod(s,root+f'/BaseRunner{j}',(x,-.081,.009),(x,.081,.009),.003,steel)
    # One divided rack on the clean-side deck, with dry bays outside the two board slots.
    for j,x in enumerate([-.083,.083]):
        rod(s,root+f'/DishRunner{j}',(x,-.357,.008),(x,.282,.008),.008,steel)
    for dish,dry in enumerate(DRY):
        cy=dry[1]-RACK[1]
        offsets=(-.055,-.018,.018,.055) if dish==0 else (-.025,0,.025)
        for j,dy in enumerate(offsets):
            rod(s,root+f'/DishRail{dish}_{j}',(-.091,cy+dy,.018),(.091,cy+dy,.018),.004,steel)
    from surfaces import build as add_surfaces
    add_surfaces(s,refs.parent)
    scene=next((p for p in s.Traverse() if p.IsA(P.Scene)),None)
    if scene is None:scene=P.Scene.Define(s,'/World/Gravity').GetPrim()
    P.Scene(scene).CreateGravityDirectionAttr((0,0,-1));P.Scene(scene).CreateGravityMagnitudeAttr(9.81)
    s.GetRootLayer().Save()
    return s

def build(filename,refs):
    from pxr import PhysxSchema as X
    s=compose(filename,refs)
    for k in NAMES:
        p=s.GetPrimAtPath(PATH[k])
        X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0)
        body=X.PhysxRigidBodyAPI.Apply(p)
        body.CreateSleepThresholdAttr(0);body.CreateSolverPositionIterationCountAttr(12)
        body.CreateSolverVelocityIterationCountAttr(4)
        if k not in VALVES:body.CreateEnableCCDAttr(True)
        body.CreateLinearDampingAttr(.015);body.CreateAngularDampingAttr(18. if k in VALVES else .15)
    for prim in s.Traverse():
        if prim.HasAPI(P.CollisionAPI):
            col=X.PhysxCollisionAPI.Apply(prim)
            col.CreateContactOffsetAttr(.00045);col.CreateRestOffsetAttr(0)
    scene=next(p for p in s.Traverse() if p.IsA(P.Scene))
    ps=X.PhysxSceneAPI.Apply(scene);ps.CreateTimeStepsPerSecondAttr(20*SUB);ps.CreateEnableGPUDynamicsAttr(False)
    ps.CreateEnableCCDAttr(True);ps.CreateBroadphaseTypeAttr('MBP')
    s.GetRootLayer().Save()
