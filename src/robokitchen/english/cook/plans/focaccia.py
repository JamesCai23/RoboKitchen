"""10C5. Physically carried rosemary and a crust/crumb thermal partition.

A sprig starts on a separate saucer. The tool can close a breakaway seal
only after striking that sprig. It releases over a previously formed well.
Gravity, dough contact and friction alone retain it after release. No tool
or phase can directly increment the material or score counters.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial.transform import Rotation
from ..bodies import vectors
from ..wet.geometry import configure
from ..wet.utensil import Guide
from . import bread
from .meter import impulse
from .roasting import dish,rounded
VERSION='focaccia-2'
PLATE='ENRosemaryPlate'
TIP=bread.BLADES['10C5']
HERBS=tuple(f'ENRosemary{i}' for i in range(6))
MASS=.005/len(HERBS)
HOME=np.array([.285,.14,.921])
TARGETS=((-0.134,-.08),(0.,-.08),(.134,-.08),(-.067,.027),(.067,.027),(0.,.08))
SHELL=.24
CRUST_G=45.
CRUMB_G=330.
K=1.72


def advance(p,qa,qt,loss,dt,capacity,latent):
    """Outer crust receives oven flux and crumb receives base conduction.

    Two finite parts of the 375 g water supply evaporate independently.
    Effective conductivity 0.18 W/(m K), exchange length about 8.7 mm.
    The brush water is accounted in its separate non-inertial film ledger.
    """
    exchange=K*dt*(p.C-p.core)
    a=capacity*SHELL
    b=capacity-a
    p.C+=(qa-loss-exchange)/a
    p.core+=(qt+exchange)/b
    dry=min(max(0.,p.C-100.)*a/latent,max(0.,CRUST_G-p.crust_vapor))
    wet=min(max(0.,p.core-100.)*b/latent,max(0.,CRUMB_G-p.crumb_vapor))
    p.C-=dry*latent/a
    p.core-=wet*latent/b
    p.crust_vapor+=dry
    p.crumb_vapor+=wet
    return dry+wet


def sprig(i):
    """A woody stem and individual pairs of narrow, tapered leaves."""
    from robokitchen.english.cook.bridge.mesh import _surface
    rng=np.random.default_rng(2188+i)
    vertices=[];colors=[];faces=[]
    n=0
    def add(base,vector,rx,rz,rgb):
        nonlocal n
        axis=np.array(vector)
        tangent=np.cross(axis,[0.,0.,1.])
        tangent/=np.linalg.norm(tangent)
        norm=np.cross(tangent,axis)/np.linalg.norm(axis)
        theta=np.arange(8)*math.tau/8
        band=np.cos(theta)[:,None]*tangent*rx+np.sin(theta)[:,None]*norm*rz
        shape=np.array([base+alpha*axis+scale*band+[0.,0.,.00056*math.sin(alpha*math.pi)]
                           for alpha,scale in ((0.,.54),(.25,.98),(.68,1.),(.92,.66),(1.,.1))])
        points,tri=_surface(shape)
        vertices.append(points)
        colors.append(rng.uniform(.93,1.08,(len(points),1))*rgb)
        faces.append(tri+n)
        n+=len(points)
    add([-.012,0.,-.00086],[.024,.0004,.0006],.00083,.00071,[.44,.412,.186])
    for slot,x in enumerate(np.linspace(-.011,.006,11)):
        for sign in (-1,1):
            vector=[rng.uniform(.005,.010),sign*rng.uniform(.0035,.0087),rng.uniform(.001,.005)]
            add([x,.0003*slot/11.,-.00032],vector,.00082,.00036,
                [rng.uniform(.153,.27),rng.uniform(.297,.458),.086])
    cloud=np.vstack([rounded(.012,.0052,.0025,z,4) for z in (-.0017,.0025)])
    return np.vstack(vertices),np.vstack(faces),cloud,np.vstack(colors)


class Herbs:
    def __init__(self):
        self.seal=None
        self.witness=Evidence()
        self.visual={}

    def install(self,stage,usd_only):
        from robokitchen.english.cook.bridge.native import body
        from pxr import UsdGeom
        dish(stage,PLATE,HOME,.110,.055,.010,.19,usd_only)
        for i,name in enumerate(HERBS):
            at=HOME+[(i%3-1)*.059,(i//3-.5)*.041,.0025]
            rot=Rotation.from_euler('z',(-.37,.06,.53,-.8,.48,-.62)[i]).as_matrix()
            v,f,cloud,c=sprig(i)
            obj=body(stage,name,at,rot,MASS,[cloud],(v,f))
            configure(obj,MASS,[0.,0.,0.],[1.1e-8,4.9e-8,5.3e-8],usd_only)
            attr=UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex')
            attr.Set(vectors(c**2.2))
            self.visual[name]=(attr,c)

    def paint(self,part):
        for name,(attr,c) in self.visual.items():
            if name in self.witness.still:
                a=min(1.,part.brown*.84+part.set_frac*.49)
                attr.Set(vectors(np.clip(c*(1.-a)+np.array([.211,.166,.058])*a,0.,1.)**2.2))

    def run(self,t):
        from pxr import Gf,Usd,UsdPhysics as P
        g=Guide(t,TIP,bread.MASS['10C5'],[0.,0.,.081],[.018,.018,.074],6.)
        g.stiff=True
        origin,rot=g.pos.copy(),g.rot.copy()
        g.go(t,'pick_herb_tool',origin+[0.,0.,.152])
        g.go(t,'orient_herb_tool',origin+[0.,0.,.186],np.eye(3))
        stage=t.k.stage
        p=t.plan.parts[0]
        t.capture('rosemary-sprigs','herbs')
        ready=[pt for pt,d in zip(t.plan.shaping.points,t.plan.shaping.load) if d>=.0035]
        for i,name in enumerate(HERBS):
            if not ready:break
            j=int(np.argmin([np.linalg.norm(v-TARGETS[i]) for v in ready]))
            dest=ready.pop(j)
            at=t.pos(name).copy()
            g.go(t,'aim_sprig',at+[0.,0.,.075],speed=.26)
            g.go(t,'press_sprig',at+[0.,0.,.0016],duration=.77)
            g.pause(t,'grasp_sprig',.2)
            if impulse(t.row,TIP,name)<=1.e-6:
                g.go(t,'retreat_empty',at+[0.,0.,.095])
                continue
            a,ra=t.k.read(TIP)
            x,rb=t.k.read(name)
            q=Rotation.from_matrix(ra.T@rb).as_quat()
            with Usd.EditContext(stage,stage.GetSessionLayer()):
                joint=P.FixedJoint.Define(stage,f'/World/ENRosemarySeal{i}')
                joint.CreateBody0Rel().SetTargets(['/World/'+TIP])
                joint.CreateBody1Rel().SetTargets(['/World/'+name])
                joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,ra.T@(x-a))))
                joint.CreateLocalRot0Attr(Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))))
                joint.CreateBreakForceAttr(.70)
                joint.CreateBreakTorqueAttr(.018)
                joint.CreateCollisionEnabledAttr(False)
            self.seal=name
            g.payload=MASS
            g.go(t,'lift_sprig',at+[0.,0.,.088],duration=.84)
            pos,r=t.k.read(p.name)
            goal=pos+r@np.r_[dest,p.height*.5+.0033]
            g.go(t,'carry_sprig',goal+[0.,0.,.085],speed=.25)
            g.go(t,'press_herb_into_well',goal,duration=.92)
            g.pause(t,'seat_herb',.30)
            with Usd.EditContext(stage,stage.GetSessionLayer()):
                stage.RemovePrim(joint.GetPath())
            self.seal=None
            g.payload=0.
            g.go(t,'withdraw_after_herb',goal+[0.,0.,.090],duration=.74)
        g.go(t,'raise_herb_tool',g.pos+[0.,0.,.082])
        g.go(t,'return_herb_tool',origin+[0.,0.,.185])
        g.go(t,'rotate_herb_tool',origin+[0.,0.,.155],rot)
        g.go(t,'stow_herb_tool',origin)
        t.wait(.85,'settle_sprigs')
        t.capture('rosemary-in-wells','prep')

    def account(self,p,info,rules,served):
        tag=next(q for q in rules['lots'] if q['kind']=='rosemary')
        mass=MASS*1000.*len(HERBS)
        on_loaf=MASS*1000.*len(self.witness.still) if served else 0.
        info['inputs'].append(dict(tag,mass_g=mass))
        info['outputs'].append(dict(id=tag['id'],served_g=on_loaf,retained_g=mass-on_loaf,
                                    evaporated_g=0.,waste_g=0.))
        info.update(focaccia=dict(version=VERSION,herb_dose_g=mass,herb_tracked=sorted(self.witness.still),
                        crust_vapor_g=p.crust_vapor,crumb_vapor_g=p.crumb_vapor,
                        measured_pressure_Ns=self.witness.integral.copy(),support_s=self.witness.support_s.copy()),
                    reference_frames_s=[127.,133.,139.,145.,151.,157.,163.,169.,175.,181.,187.],
                    reference_observation='Finger impressions, brine, rosemary in wells, browned raised dough, hot oil and cutting. Only tool docking, brush brine and sprig placement precede baking here.')


class Evidence:
    """Detect load, lift, insertion and retention using support and world poses."""
    def __init__(self):
        self.board=set()
        self.touched=set()
        self.lifted=set()
        self.integral={n:0. for n in HERBS}
        self.support_s={n:0. for n in HERBS}
        self.loaded={}
        self.still=set()
        self.before=None
        self.last=None
        self.last_contact=set()
        self.complete=True
        self.transit=True

    def sample(self,row,food,forming,brush):
        piece=row['pieces'][0]
        tool=row['tools'][TIP]['xyz_m']
        pad=row.get('herb_grip')
        if pad:
            self.complete &= (pad in HERBS and bool(row.get('fixture'))
                              and row['fixture']['body']==TIP and
                              (pad in self.last_contact or (self.last and self.last.get('herb_grip')==pad)))
        dt=.05 if self.last else 0.
        contacts=set()
        now=set()
        mat=Rotation.from_quat(piece['quat']).as_matrix()
        if self.before is None and row['oven']['tray_seated']:
            self.before=set(self.still)
        for name in HERBS:
            at=np.asarray(row['tools'][name]['xyz_m'])
            if self.last:
                self.transit &= math.dist(at,self.last['tools'][name]['xyz_m'])<.035
            if impulse(row,name,PLATE)>1.e-7:self.board.add(name)
            if impulse(row,name,TIP)>1.e-6:
                contacts.add(name)
                if name in self.board:self.touched.add(name)
            if pad==name and name in self.touched and math.dist(at,tool)<.008:
                if at[2]>HOME[2]+.034:self.lifted.add(name)
            j=impulse(row,name,food)
            local=mat.T@(at-piece['xyz'])
            if j<=1.e-9 or local[2]<.005 or local[2]>.024:continue
            self.support_s[name]+=dt
            if name in self.loaded:
                if np.linalg.norm(local[:2]-self.loaded[name])<=.015:
                    now.add(name)
                continue
            if (name not in self.lifted or self.before is not None or pad!=name or
                 math.dist(at,tool)>.008 or brush.covered.mean()<.8 or not forming.formed()):continue
            nearby=[v for v,d in zip(forming.points,forming.load)
                    if d>=.0035 and np.linalg.norm(v-local[:2])<.012]
            if not nearby:continue
            pt=min(nearby,key=lambda v:np.linalg.norm(v-local[:2]))
            if any(np.linalg.norm(pt-q)<.02 for q in self.loaded.values()):continue
            self.integral[name]+=max(0.,j-MASS*9.81*dt)
            if self.integral[name]>=.003:
                self.loaded[name]=pt.copy()
                now.add(name)
        self.still=now
        self.last=row
        self.last_contact=contacts
        return dict(rosemary_in_dimple_count=len(now),rosemary_pressed_count=len(self.loaded),
                    rosemary_tool_lift_count=len(self.lifted),rosemary_on_loaf_g=len(now)*MASS*1000.,
                    loaf_brown_frac=piece['brown'],crumb_set_frac=piece['set_frac'])


def paint(p,shaping,brush):
    """Temperature-dependent border, bubbles and browning on the dough mesh."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    from pxr import UsdGeom
    from ..surface import upload
    sig=(tuple(np.round(shaping.load,4)),int(brush.covered.sum()),round(p.set_frac,2),
         round(p.brown,2),round(p.crust_vapor/CRUST_G,2),round(min(p.core,100.)/100.,2))
    if sig==getattr(p,'bake_sig',None):return
    p.bake_sig=sig
    v,f=p.original
    x,y,z=v.T
    if not hasattr(p,'foam'):
        rng=np.random.default_rng(3401)
        # Two correlated bubble scales and point grain on the actual metric grid.
        nx,ny=int(.344/.00175)+1,int(.244/.00175)+1
        zz=np.zeros(len(x))
        coarse=np.zeros(len(x))
        small=np.zeros(len(x))
        for arr,sig_px in ((coarse,7.),(small,1.9)):
            a=gaussian_filter(rng.normal(size=(ny,nx)),sig_px).ravel()
            arr[:len(a)]=a/max(.001,np.std(a))
        _,idx=cKDTree(brush.points).query(v[:,:2])
        p.foam=(coarse,small,rng.normal(size=len(x)),idx)
    coarse,small,grain,idx=p.foam
    top=np.clip(z*109.+.24,0.,1.)
    wet=brush.covered[0,idx]*top
    wall=np.clip((np.maximum(abs(x)/.172,abs(y)/.122)-.86)/.14,0.,1.)
    relief=np.zeros_like(x)
    wells=np.zeros_like(x)
    for xy,depth in zip(shaping.points,shaping.load):
        u=((x-xy[0])**2+(y-xy[1])**2)/.011**2
        relief+=depth*(np.exp(-u/4.)-4.*np.exp(-u))/3.
        wells+=np.minimum(1.,depth/.004)*np.exp(-u*.53)
    wells=np.minimum(1.,wells)
    gas=np.clip((p.core-28.)/72.,0.,1.)*.4+p.set_frac*.6
    lift=gas*(.00245+.00078*coarse+.00022*small)*(1.-wells)
    low=.00065*coarse+.000255*small+.000045*grain
    pts=v.copy()
    pts[:,2]+=(relief+lift+low-.00055*wall)*top
    # Dry exposed hills darken first. Sheltered pits retain more oil.
    dry=p.crust_vapor/CRUST_G
    color=np.tile([.946,.890,.764],(len(x),1))
    color+=wet[:,None]*[.015,-.045,-.163]
    color+=dry*top[:,None]*[.003,-.036,-.093]
    dose=np.clip(p.brown*(.91+.16*coarse+.12*small+.065*grain+.35*wall-.62*wells),0.,1.4)
    golden=np.clip(dose*1.46,0.,1.)
    toast=np.clip((dose-.53)*1.28,0.,1.)
    color+=golden[:,None]*([.899,.573,.218]-color)
    color+=toast[:,None]*([.478,.186,.069]-color)
    color*=(1.+.033*grain+.024*small+.017*coarse-.29*wells)[:,None]
    salt=(grain>2.48)&(wet>.75)
    color[salt]=[.968,.914,.822]
    pts[salt,2]+=.00032
    p.xyz=pts
    upload(UsdGeom.Mesh(p.color.GetAttr().GetPrim()),pts,f,np.clip(color,0.,1.)**2.2)
