"""Session-authored cookware, a mobile cutting tray and pre-scored produce."""
from itertools import product
import numpy as np
from robokitchen.english.cook.bodies import ring,vectors,saucer
from robokitchen.english.cook.wet.geometry import configure,cup,particle
from .model import KEYS,GR,ST,NAME,BOARD,FORK,BOWL,COVER,CHOP,POT,VIALS,MASK,CUTS,I,J,PITCH

BASIN = np.array([-1.018,.381,.933])
PREP = np.array([-1.478,-.260,.937])
REST = np.array([-1.187,-.339,.928])
LID = np.array([-.978,.055,.928])
VESSELS = dict(grain=(-1.414,.428),feta=(-1.73,.373),pesto=(-1.737,.16),nuts=(-1.74,-.078))
KNIFE = np.array([-1.078,-.262,.928])
# knife spans the five parallel rows on the trough, from -y to +y
TONE = (.48,.26,.107)

def solid(stage,name,at,kg,clouds,tones,cm,inertia,usd):
    from pxr import UsdGeom
    from robokitchen.english.cook.bridge.native import body,_hull
    from .details import finish
    pieces=[(*_hull(np.asarray(cloud)),tone) for cloud,tone in zip(clouds,tones,strict=True)]
    verts,faces,colors=finish(name,pieces)
    obj=body(stage,name,at,np.eye(3),kg,clouds,(verts,faces))
    configure(obj,kg,cm,inertia,usd)
    UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(colors))
    return obj,verts

def box(mid,size):
    return np.array(mid)+np.array(size)*np.array(list(product((-.5,.5),repeat=3)))

def disk(r,z,h):
    return np.vstack([np.c_[ring(40,r),np.full(40,a)] for a in (z,z+h)])

def utensils(stage,usd):
    saucer(stage,BOWL,BASIN,.121,.076,usd)
    solid(stage,COVER,LID,.19,[disk(.126,0,.005),disk(.021,.005,.021),disk(.025,.026,.007)],
          [( .26,.38,.35),TONE,TONE],(0,0,.006),(.00084,.00084,.00157),usd)
    # Swept, tapered wedge with thicker upper edge supported by its handle.
    blade=np.array([[sx*width,sy*.072,h] for sx,sy in product((-1,1),repeat=2)
                  for width,h in ((.00025,0),(.0026,.006),(.0031,.021),(.0032,.048))])
    solid(stage,CHOP,KNIFE,.143,[blade,box([0,0,.067],[.015,.044,.041]),
            box([0,0,.095],[.018,.132,.023])],[(.48,.54,.58),(.18,.24,.25),TONE],
            (0,0,.054),(.000445,.000184,.000279),usd)
    # Four steel tines and tapered shoulder.
    fork=[box([i*.0055,0,.017],[.0028,.0038,.034]) for i in (-1.5,-.5,.5,1.5)]
    fork += [box([0,0,.037],[.021,.005,.008]),box([0,0,.098],[.009,.006,.118])]
    solid(stage,FORK,REST,.045,fork,[(.555,.622,.616)]*6,(0,0,.081),(.000096,.000096,.0000011),usd)
    # Side rails keep cut pieces on the board during transport. The downhill
    # end is open, with a shallow stop. Lower the pouring edge before tipping.
    trough=[box([0,0,-.004],[.172,.158,.008])]
    for sign in (-1,1):
        trough += [box([0,sign*.077,.012],[.172,.004,.024]),
                   box([sign*.084,0,.003],[.004,.15,.006])]
    solid(stage,BOARD,PREP,.33,trough,[TONE]*5,(0,0,-.003),(.00075,.0009,.00165),usd)
    for label,name in VIALS.items():
        cup(stage,name,np.array([*VESSELS[label],.933]),usd)


def food_shape(stage,p,pos,usd):
    from robokitchen.english.cook.bridge.mesh import _surface
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom
    rng = np.random.default_rng(int(p.name[-2:])+637)
    group = p.group
    if group=='onion':
        # Radial variation in tone between skin and cut flesh.
        v,f = _surface(np.array([np.c_[ring(24,r),np.full(24,z)] for r,z in
                   [(.001,-.0072),(.006,-.0072),(.0067,-.0063),(.0067,.0063),(.006,.0072),(.001,.0072)]]))
        v=v[:,[2,0,1]]
        rad=np.linalg.norm(v[:,1:],axis=1)
        col=np.where((rad<.004)[:,None],[.815,.888,.447],np.array(p.rgb)**2.2)
    elif group=='nuts':
        v,f = _surface(np.array([np.c_[ring(14,r),np.full(14,z)] for r,z in
                [(.0008,-.005),(.0035,-.003),(.0039,0.),(.0028,.004),(.0007,.006)]]))
        col=np.tile(np.array(p.rgb)**2.2,(len(v),1))
    else:
        dims={'cucumber':(.0145,.019,.018),'pepper':(.0145,.039,.009),'feta':(.016,.018,.016)}[group]
        a,b,h=np.array(dims)/2.
        u=np.linspace(0,2*np.pi,28,endpoint=False)
        xy=np.c_[np.cos(u),np.sin(u)]
        xy=np.sign(xy)*np.abs(xy)**.35*[a,b]
        loft=[]
        for scale,z in ((.35,-h),(.9,-h),(1.,-.78*h),(1.,.78*h),(.88,h),(.5,h),(.15,h)):
            layer=np.c_[scale*xy,np.full(len(xy),z)]
            if group=='pepper':layer[:,2]+=.006*(layer[:,1]/b)**2
            if group=='feta':layer += rng.normal(0,.00052,(len(layer),3))
            loft.append(layer)
        v,f=_surface(np.array(loft))
        col=np.tile(np.array(p.rgb)**2.2,(len(v),1))
        if group=='cucumber':
            col[v[:,1]>b-.0013]=[.027,.116,.016]
            col[np.abs(v[:,1])<.004]=[.653,.832,.278]
        if group=='pepper':
            col[v[:,2]>.002] *= [.99,1.36,1.2]
    col=np.clip(col*rng.uniform(.87,1.075,(len(v),1)),0,1)
    kg = .001*p.grams
    dim=np.ptp(v,axis=0)
    obj=body(stage,p.name,pos,np.eye(3),kg,[v],(v,f))
    configure(obj,kg,(0,0,0),tuple(kg*(dim@dim-dim*dim)/12),usd)
    UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(col))
    p.xyz,p.original=v,(v,f)
    p.height=dim[2]

def install(stage,parts,usd):
    from ....scenes.kitchen.live import pose
    from pxr import UsdPhysics as P,Gf,Sdf
    from robokitchen.english.cook.courses import pack
    utensils(stage,usd)
    start = pose(stage.GetPrimAtPath('/World/'+POT))[0]
    for group in ('stock','grain','pesto','feta','nuts'):
        members=np.flatnonzero(MASK[group])
        origin=start+[0,0,.006] if group=='stock' else np.array([*VESSELS[group],.933])
        for i,offset in zip(members,pack(members,parts),strict=True):
            if group in ('feta','nuts'):
                food_shape(stage,parts[i],origin+offset,usd)
            else:
                particle(stage,parts[i],origin+offset,usd,.145)
    for group,lines in CUTS.items():
        for line,(y,z) in zip(lines,dict(pepper=[(-.043,.005)],cucumber=[(-.011,.0096),(.010,.0096)],
                                            onion=[(.029,.0073),(.044,.0073)])[group],strict=True):
            for col,i in enumerate(line):
                food_shape(stage,parts[i],PREP+[(col-3.5)*PITCH,y,z],usd)
    # Native breakable constraints. No callback may toggle or delete a seam.
    for i,j in zip(I,J):
        joint=P.FixedJoint.Define(stage,'/World/ENSeam%02d'%i)
        joint.CreateBody0Rel().SetTargets([Sdf.Path('/World/'+NAME[i])])
        joint.CreateBody1Rel().SetTargets([Sdf.Path('/World/'+NAME[j])])
        joint.CreateLocalPos0Attr(Gf.Vec3f(.5*PITCH,0,0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(-.5*PITCH,0,0))
        joint.CreateBreakForceAttr(.28)
        joint.CreateBreakTorqueAttr(.0035)
        joint.CreateCollisionEnabledAttr(True)
