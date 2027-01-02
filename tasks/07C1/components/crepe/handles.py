"""Contact geometry on the selected components. No hand joints connect to food."""
from pathlib import Path
import math,json
import numpy as np
from pxr import Gf,UsdGeom as G, UsdPhysics as P, PhysxSchema as X, UsdShade as Sh
from . import cups
from .design import LOTS,HEIGHT,HOB,STEM,PARK,PLATE

def setup(k,room):
    fn=json.loads((room/'function.json').read_text())
    layout=json.loads((room/'interaction.json').read_text())
    if fn['dials']!=['FieldNear','FieldFar'] or fn['kind']!='induction':
        raise RuntimeError('Expected the original two induction controls')
    if np.linalg.norm(np.array(layout['burners'][0]['center'])-HOB)>.002:
        raise RuntimeError('Unexpected 07C1 induction field location')
    dials=[]
    for name in fn['dials']:
        path='/World/'+name
        prim=k.stage.GetPrimAtPath(path)
        hinge=P.RevoluteJoint.Get(k.stage,path+'/joint')
        if not prim or not prim.IsActive() or not hinge or not hinge.GetPrim().IsActive():
            raise RuntimeError('Missing operable 07C1 dial '+name)
        if (hinge.GetAxisAttr().Get()!='Z' or hinge.GetLowerLimitAttr().Get()!=0
              or hinge.GetUpperLimitAttr().Get()!=102
              or not k.stage.GetPrimAtPath(path+'/Dial').HasAPI(P.CollisionAPI)):
            raise RuntimeError('Incorrect 07C1 dial joint')
        P.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
        drive=P.DriveAPI.Apply(hinge.GetPrim(),'angular')
        drive.CreateStiffnessAttr(0.)
        drive.CreateDampingAttr(.04)
        drive.CreateTargetVelocityAttr(0.)
        drive.CreateMaxForceAttr(1.1)
        X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        dials.append((name,float(hinge.GetUpperLimitAttr().Get())))
    for b in k.bodies.values():
        X.PhysxContactReportAPI.Apply(k.stage.GetPrimAtPath(b.path)).CreateThresholdAttr(0.)
    grip=Sh.Material.Get(k.stage,'/World/Looks/Grip')
    if not grip:raise RuntimeError('kitchen_07 grip material missing')
    def shape(b,label,kind,p,size,axis=None,visible=None):
        path=b.path+'/'+label
        if kind=='box':
            g=G.Cube.Define(k.stage,path);g.CreateSizeAttr(1.)
        elif kind=='tube':
            g=G.Capsule.Define(k.stage,path)
            g.CreateRadiusAttr(size[0]);g.CreateHeightAttr(size[1]);g.CreateAxisAttr('Z')
        else:
            g=G.Cylinder.Define(k.stage,path)
            g.CreateRadiusAttr(size[0]);g.CreateHeightAttr(size[1]);g.CreateAxisAttr('Z')
        g.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
        if axis is not None:
            q=Gf.Rotation(Gf.Vec3d(0.,0.,1.),Gf.Vec3d(*map(float,axis))).GetQuat()
            g.AddOrientOp(G.XformOp.PrecisionDouble).Set(q)
        if kind=='box':g.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
        if visible is None:g.CreateVisibilityAttr('invisible')
        binding=Sh.MaterialBindingAPI.Apply(g.GetPrim())
        if visible:binding.Bind(k.mats[visible])
        binding.Bind(grip,Sh.Tokens.weakerThanDescendants,'physics')
        P.CollisionAPI.Apply(g.GetPrim())
        api=X.PhysxCollisionAPI.Apply(g.GetPrim())
        api.CreateContactOffsetAttr(.00055)
        api.CreateRestOffsetAttr(0.)
    def shaft(b,key,a,c,r):
        a,c=np.array(a),np.array(c)
        shape(b,key,'tube',(a+c)*.5,(r,float(np.linalg.norm(c-a))),c-a)
    # The bowl's scale base used to be its only rigid collider. A closed
    # solid hull would seal the opening, so use thin annular facets following
    # the actual inner profile. Keep the ladle's original, finer analytical
    # wall/shaft reaction (contact.py) as its sole side-wall interaction.
    bowl=k.bodies['Bowl']
    group=P.CollisionGroup.Define(k.stage,k.root+'/BowlShell')
    ladle_group=P.CollisionGroup.Define(k.stage,k.root+'/AnalyticLadle')
    ladle_group.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(k.bodies['Ladle'].path)
    group.CreateFilteredGroupsRel().AddTarget(ladle_group.GetPath())
    walls=group.GetCollidersCollectionAPI().CreateIncludesRel()
    sides=24
    rings=np.linspace(math.sqrt(.026**2+.118*.003),math.sqrt(.026**2+.118*.094),6)
    for j,(r0,r1) in enumerate(zip(rings,rings[1:])):
        for i in range(sides):
            path=bowl.path+f'/Wall{j}_{i}'
            g=G.Mesh.Define(k.stage,path)
            pts=[]
            for r in (r0,r1):
                z=(r*r-.026**2)/.118
                for dr,side in ((0,i),(.003,i),(.003,i+1),(0,i+1)):
                    angle=2*math.pi*side/sides
                    pts.append(Gf.Vec3f((r+dr)*math.cos(angle),(r+dr)*math.sin(angle),z))
            g.CreatePointsAttr(pts)
            g.CreateFaceVertexCountsAttr([4]*6)
            g.CreateFaceVertexIndicesAttr([3,2,1,0,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
            g.CreateSubdivisionSchemeAttr('none')
            g.CreateVisibilityAttr('invisible')
            P.CollisionAPI.Apply(g.GetPrim())
            P.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
            co=X.PhysxCollisionAPI.Apply(g.GetPrim())
            # Begin predicting fast rim contacts before the next 120 Hz
            # substep. The rest surface remains on the physical wall.
            co.CreateContactOffsetAttr(.006)
            co.CreateRestOffsetAttr(0.)
            walls.AddTarget(g.GetPath())
    for name,(_,_,r) in LOTS.items():
        b=k.bodies[name]
        if name=='Eggs':continue
        h=HEIGHT[name]
        # A narrow ceramic lug stays within the existing radial work area.
        # The lower 5 mm already has a native collider in the selected release.
        shape(b,'Side','cylinder',(0,0,(.005+h)*.5),(r+.001,h-.005))
        shape(b,'Ear','box',(0,r+.012,h*.66),(.018,.026,min(.034,h*.65)),visible=cups.GLAZE[name])
        center,size,*_=cups.tag(name)
        shape(b,'RimContact','box',center,size,cups.FRONT)
    b=k.bodies['Eggs']
    # Carry the two intact eggs on the original frame. A separate upper
    # opposed squeeze at the spring grips opens the paired internal hinges.
    shape(b,'Spine','box',(0,0,.040),(.013,.006,.078),visible='steel')
    shape(b,'Yoke','box',(0,0,.056),(.007,.064,.006),visible='steel')
    shape(b,'Bridge','box',(0,0,.075),(.043,.025,.007),visible='steel')
    for side in (-1,1):
        shape(b,'Squeeze'+('L' if side<0 else 'R'),'box',
              (.018*side,0,.092),(.007,.042,.031),visible='black')
    shape(b,'Carry','box',(0,.051,.056),(.019,.045,.012),visible='black')
    # A folded ridge allows two fingers to grasp the paper above the
    # counter. The original bottom, force and oil uptake surfaces are kept.
    shape(k.bodies['Paper'],'FoldGrip','box',(0,0,.010),(.018,.033,.014),visible='ceramic')
    shaft(k.bodies['Whisk'],'Shaft',(0,0,.092),(0,0,.206),.009)
    for j,(a,c) in enumerate(zip(STEM,STEM[1:])):
        shaft(k.bodies['Ladle'],'StemContact%d'%j,a,c,.005)
    shaft(k.bodies['Pan'],'HandleContact',(0,-.172,.035),(0,-.299,.050),.013)
    shaft(k.bodies['Turner'],'HandleContact',(-.179,0,.025),(-.286,0,.035),.010)
    # The fixed plate supports the cloth solver directly. A thin static base
    # also lets the host robot and rigid tools meet the dish.
    plate=G.Cylinder.Define(k.stage,k.root+'/Plate/BaseContact')
    plate.CreateHeightAttr(.003);plate.CreateRadiusAttr(.107)
    plate.AddTranslateOp().Set(Gf.Vec3d(0.,0.,.0035))
    plate.CreateVisibilityAttr('invisible')
    P.CollisionAPI.Apply(plate.GetPrim())
    X.PhysxCollisionAPI.Apply(plate.GetPrim()).CreateContactOffsetAttr(.00055)
    return dials
