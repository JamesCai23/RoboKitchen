"""One pierced serving ladle. The pierced outer rim straddles two stockpot rails.

The central bowl stores both food and broth. The inner contour used by collision,
the optical shell and volume integration comes from the same rounded profile.
The rails leave two open slots in the turned-out rim, never in the liquid well.
"""
import math
import numpy as np
from . import finishes as f
from .shape import body,solid,material

X,Y,R=.0195,.0555,.014
T=.0015
BASE=.0015
LIP=.0420
DEPTH=LIP-BASE
RAIL=.0254
RAIL_WIDTH=.0044
RAIL_TOP=.0705
RAIL_HALF=.0445
PICKUP=.014
OUTER=.0299
FRONT=.050
STEEL=(.52,.535,.562)

def contour(d=0.):
    return f.profile(X+d,Y+d,R+d,n=12)

XY=contour()
N=len(XY)
AREA=.5*float(np.sum(XY[:,0]*np.roll(XY[:,1],-1)-XY[:,1]*np.roll(XY[:,0],-1)))
CAPACITY=DEPTH*AREA*1.e6
LIPS=np.column_stack([XY,np.full(N,LIP)])
BOTTOM=np.column_stack([XY,np.full(N,BASE)])
POLY=(np.vstack([BOTTOM,LIPS]),np.asarray([(j,(j+1)%N) for j in range(N)]+
      [(j+N,(j+1)%N+N) for j in range(N)]+[(j,j+N) for j in range(N)]))

def inside(xy):
    d=np.maximum(abs(xy)-[X-R,Y-R],0.)
    return np.sum(d*d,axis=-1)<=R*R

# Cross-section quadrature for gravity-clipped head. At zero tilt the
# section is normalized to the polygon area to avoid sampling bias.
_mesh=np.mgrid[-X:X:36j,-Y:Y:88j].reshape(2,-1).T
GRID=_mesh[inside(_mesh)]

def tool(stage,n,rest):
    from pxr import Gf,UsdPhysics as U
    node=body(stage,n,rest+[0,0,.012],.255)
    mass=U.MassAPI(node)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0,-.032,.059))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.00123,.00102,.00052))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
    # Bottom contact sheet, rectangular centre plus two curved end sections.
    solid(stage,node,'BaseCross',(0.,0.,0.),(2*(X+T),2*(Y-R),.003),None)
    solid(stage,node,'BaseSpine',(0.,0.,0.),(2*(X-R),2*(Y+T),.003),None)
    for j in range(4):
        solid(stage,node,'Round%d'%j,((X-R)*(-1 if j%2 else 1),
            (Y-R)*(-1 if j<2 else 1),0.),(R+T,.003),None)
    # Measured in trial f: the leading two cubes formed a friction arch
    # against the wet nose even at 135 degrees. Bind a low-friction wetted
    # finish on the inner walls only. Rails and the support bottom retain
    # their previous grip. This is a material prior, not a calibration.
    from pxr import UsdShade as Sh, Sdf
    lining=Sh.Material.Define(stage,'/World/OpsMaterials/StockWettedSteel')
    wet=U.MaterialAPI.Apply(lining.GetPrim())
    wet.CreateStaticFrictionAttr(.128)
    wet.CreateDynamicFrictionAttr(.092)
    wet.CreateRestitutionAttr(.01)
    # Author the same API attributes in offline USD and in Kit.
    lining.GetPrim().AddAppliedSchema('PhysxMaterialAPI')
    lining.GetPrim().CreateAttribute('physxMaterial:frictionCombineMode',Sdf.ValueTypeNames.Token,custom=False).Set('min')
    for j,(a,b) in enumerate(zip(XY,np.roll(XY,-1,axis=0))):
        delta=b-a
        length=np.linalg.norm(delta)
        outer=np.array([delta[1],-delta[0]])/length
        c=.5*(a+b)+T*.5*outer
        wall=solid(stage,node,'Wall%d'%j,(*c,LIP*.5),(length+.00015,T,LIP),None,math.atan2(delta[1],delta[0]))
        Sh.MaterialBindingAPI.Apply(wall.GetPrim()).Bind(lining,materialPurpose='physics')
    hull=[]
    for z,d in [(-BASE,-.001),(-.001,.00065),(.0005,T),(.003,T),(LIP-.001,T),
                (LIP-.00035,T+.0002),(LIP+.00018,.00083),(LIP,0.),
                (LIP-.0008,0.),(.003,0.),(BASE,-.0012)]:
        hull.append(np.column_stack([contour(d),np.full(N,z)]))
    f.skin(stage,node,'DrawnSteel',hull,STEEL,'alloy')
    # Rounded continuous heel fixes both guides to the cupped handle.
    def tab(name,c,size,r=.003):
        solid(stage,node,name+'Shell',c,size,None)
        f.bevel(stage,node,name,c,size,min(r,.45*min(size[:2])),.00041,STEEL)
    tab('Apron',(0.,-.054,.043),(.070,.013,.0024),.006)
    # The heel joins the two guides behind the end of the rails. Adjacent
    # strips sit at 0.9 mm intervals to roll the food towards the basin.
    from pxr import UsdShade as Sh
    finish=Sh.Material.Define(stage,'/World/OpsMaterials/WetSteel')
    contact=U.MaterialAPI.Apply(finish.GetPrim())
    contact.CreateStaticFrictionAttr(.235)
    contact.CreateDynamicFrictionAttr(.17)
    contact.CreateRestitutionAttr(.012)
    for side in [-1,1]:
        tag='East' if side>0 else 'West'
        for j in range(4):
            x=side*(OUTER+.0012+.00232*j)
            z=.0505+.0009*j
            c=(x,-.002,z)
            size=(.00242,.107-.002*j,.0021)
            slip=solid(stage,node,tag+'Seat%d'%j,c,size,None)
            Sh.MaterialBindingAPI.Apply(slip.GetPrim()).Bind(finish,materialPurpose='physics')
        # Curved rolled side wall including physical upstand. No spanning floor.
        loops=[]
        for u in np.linspace(0.,1.,47):
            y=-.055+.106*u
            frac=(1.-(2*u-1.)**8)
            q=f.profile(.00468,.00108,.00068,6)
            x=side*(OUTER+.0046)+q[:,0]*(.38+.62*frac)
            z=.05181+side*.387*q[:,0]+q[:,1]
            loops.append(np.column_stack([x,np.full(len(x),y),z]))
        f.skin(stage,node,tag+'Return',loops,STEEL)
        tab(tag+'Bend',(side*.03865,-.004,.0555),(.00205,.099,.0058),.00092)
        tab(tag+'Heel',(side*.032,-.052,.047),(.008,.008,.010),.002)
    # Handle and curved shank share the segment centres with their colliders.
    def neck(u):
        return -.057-.036*np.sin(u*1.63),.035+.123*u
    loops=[]
    for u in np.linspace(0.,1.,45):
        y,z=neck(u);q=f.profile(.006+.005*(1.-u)**6,.0029,.0021,6)
        loops.append(np.column_stack((q+[0.,y],np.full(len(q),z))))
    f.skin(stage,node,'Shoulder',loops,STEEL)
    for j in range(14):
        y,z=neck((j+.5)/14.)
        solid(stage,node,'Shank%d'%j,(0,y,z),(.013,.007,.010),None)
    s=[(.147,.008),(.153,.011),(.176,.01),(.207,.009),(.244,.012),(.251,.009),(.253,.003)]
    f.grain(stage,node,'Chestnut',[((0.,-.093,h),r,.87*r) for h,r in [(h,np.interp(h,*np.array(s).T)) for h in np.linspace(.147,.253,95)]])
    f.lathe(stage,node,'Ferrule',0,-.093,[(.008,.143),(.0105,.146),(.0116,.153),(.011,.156)],(.44,.226,.054),'copper',caps=False)
    solid(stage,node,'WoodCore',(0,-.093,.201),(.0104,.103),None)
    return node

def rails(stage,pot,xs,y):
    for j,x in enumerate(xs):
        for i,dx in enumerate([-RAIL,RAIL]):
            solid(stage,pot,'rail%d_%d'%(j,i),(x+dx,y,(.01+RAIL_TOP)*.5),
                  (RAIL_WIDTH,2*RAIL_HALF,RAIL_TOP-.01),(.41,.425,.438))
