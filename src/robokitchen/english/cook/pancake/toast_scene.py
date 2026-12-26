"""03C2 session bodies and finite pressure bonds. All food remains dynamic."""
from dataclasses import replace
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation

from ..bodies import Part
from .fry_model import RECIPES
from . import toast_loaf as s,toast_surface


def pieces():
    return [Part(key,float(g),max(half),s.H,
                 (.973,.874,.72) if i<8 else (.635,.327,.103),'toast' if i<8 else 'crust')
            for i,(key,g,half) in enumerate(zip(s.NAMES,s.W,s.HALF))]


def bond(stage,key,lhs,rhs,delta,r=None):
    from pxr import UsdPhysics as P,Gf
    joint=P.FixedJoint.Define(stage,'/World/'+key)
    joint.CreateBody0Rel().SetTargets(['/World/'+lhs])
    joint.CreateBody1Rel().SetTargets(['/World/'+rhs])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,delta)))
    if r is not None:
        quat=Rotation.from_matrix(r).as_quat()
        joint.CreateLocalRot0Attr(Gf.Quatf(float(quat[3]),Gf.Vec3f(*map(float,quat[:3]))))
    joint.CreateBreakForceAttr(12. if r is None else 5.)
    joint.CreateBreakTorqueAttr(.8 if r is None else .12)
    joint.CreateCollisionEnabledAttr(False)
    return joint


def apply(t,cuts,seals):
    from pxr import Usd
    stage=t.k.stage
    with Usd.EditContext(stage,stage.GetSessionLayer()):
        for k in cuts:
            key='/World/ENLoafSeam%02d'%k
            if not stage.GetPrimAtPath(key) or not stage.RemovePrim(key):
                raise RuntimeError('missing scored connection '+key)
        for i in seals:
            a,b=s.NAMES[i],s.NAMES[4+i]
            x,rs=t.k.read(a)
            y,rt=t.k.read(b)
            if max(abs(rs.T@(y-x)-[0.,0.,s.H]))>.004:
                raise RuntimeError('physical seal outside sandwich')
            bond(stage,'ENPeanutBond%d'%i,a,b,rs.T@(y-x),rs.T@rt)


def install(stage,parts,usd):
    from pxr import UsdGeom
    from ..couscous.shape import solid,box
    from .fry_skin import food
    wood=(.486,.242,.118)
    steel=(.611,.632,.665)
    # Slab and all twelve portions stay on the same movable board.
    board=[box([0.,0.,-.0045],[.306,.238,.009])]
    solid(stage,s.BOARD,s.ORIGIN,.713,board,[wood],(0.,0.,-.0045),(.00337,.00556,.00893),usd)
    holder=[box([0.,0.,-.003],[.066,.286,.006])]
    holder.extend(box([a*.018,0.,.020],[.025,.284,.04]) for a in (-1,1))
    solid(stage,s.REST,s.RACK,.526,holder,[wood]*3,(0.,0.,.014),(.0037,.00027,.0038),usd)
    wedge=np.array([[a*w,b*s.WIDTH,z] for a,b in product((-1,1),repeat=2)
                    for w,z in ((.00016,0.),(.00145,.007),(.00172,.024),(.0018,.046))])
    solid(stage,s.BLADE,s.RACK+[0.,0.,.001],.253,
          [wedge,box([0.,0.,.056],[.013,.035,.020]),box([0.,0.,.077],[.024,.131,.023])],
          [steel,steel,(.16,.042,.015)],(0.,0.,.044),(.00142,.00016,.00125),usd)
    toast_surface.spreader(stage,usd)
    for i,part in enumerate(parts[1:]):
        pos=s.ORIGIN+[*s.MID[i],s.H/2+.00045]
        if i<8:
            d=replace(RECIPES['03C2'],height=s.H,base=part.rgb)
            food(stage,part,d,i,pos,usd)
            toast_surface.install(stage,part,i)
            if i<4:
                mesh=UsdGeom.Mesh.Define(stage,'/World/'+part.name+'/ENPeanutLayer')
                mesh.CreateSubdivisionSchemeAttr().Set('none')
                mesh.CreateDoubleSidedAttr().Set(True)
                mesh.CreateDisplayColorPrimvar('vertex')
                mesh.MakeInvisible()
                part.layer=mesh
                part.ink=None
        else:
            size=np.r_[2*s.HALF[i],s.H]
            inertia=(np.dot(size,size)-size**2)*part.grams*.001/12.
            _,part.xyz=solid(stage,part.name,pos,part.grams*.001,[box([0.,0.,0.],size)],
                   [np.asarray(part.rgb)**2.2],(0.,0.,0.),tuple(inertia),usd)
            toast_surface.crust(stage,part,i)
    for k,(a,b,_) in enumerate(s.CUTS):
        bond(stage,'ENLoafSeam%02d'%k,s.NAMES[a],s.NAMES[b],np.r_[s.MID[b]-s.MID[a],0.])


def paint(plan):
    from ..surface import upload
    for i,part in enumerate(plan.parts[1:5]):
        points=plan.slab.points[i]
        capped=bool(plan.slab.down[i])
        if not points or part.ink==(len(points),capped):
            continue
        part.ink=(len(points),capped)
        # Pressure drives the paste into the crumb volume under a cover.
        # The remaining exposed seam darkens when the sheets are pressed.
        if capped:
            part.layer.MakeInvisible()
            for j in (1+i,5+i):
                q=plan.parts[j]
                q.tint[np.abs(q.side-.5)<.023]=[.69,.423,.195]
            continue
        x=np.linspace(-.029,.029,30)
        u,v=np.meshgrid(x,x)
        h=np.zeros_like(u)
        for a,b,g in points:
            w=np.exp(-((u-a)**2+(v-b)**2)/.000148)
            h+=w*g/(1.067e6*w.sum()*(x[1]-x[0])**2)
        ids=np.arange(h.size).reshape(h.shape)
        a,b,c,d=[v1.ravel() for v1 in (ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:])]
        faces=np.vstack([np.c_[a,c,b],np.c_[a,d,c]])
        faces=faces[h.ravel()[faces].min(axis=1)>.00004]
        if len(faces):
            ix,j=np.unique(faces,return_inverse=True)
            xyz=np.c_[u.ravel()[ix],v.ravel()[ix],s.H/2+.55*h.ravel()[ix]]
            rgb=np.tile([.594,.255,.062],(len(ix),1))
            upload(part.layer,xyz,j.reshape(-1,3),rgb)
            part.layer.MakeVisible()
    toast_surface.paint(plan.parts[1:9],plan.model.food*2)
