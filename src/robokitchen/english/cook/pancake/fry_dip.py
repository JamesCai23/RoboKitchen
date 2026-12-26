"""03C2. Six-lot egg wash and force-guided two-sided immersion before frying.

Fluid is represented by a conserved angular concentration field and a
hydrostatic level. Whisk displacement causes mixing. Only measured immersion
of held bread can remove fluid from the shallow dish.
"""
from math import atan2,cos,sin,hypot,pi
import numpy as np
from scipy.spatial.transform import Rotation

BOWL='ENWash'
WHISK='ENBatterWhisk'
CENTER=(-1.668,-1.274,.916)
PARK=(-1.770,-1.277,.921)
R=.055
AREA=pi*R*R
BREAD_AREA=.063*.063
RHO=1030.
WHISK_KG=.154
FILL=np.array([150.,12.5,51.5,.4,5.,.4])
LOTS=dict(zip(['03C2.L%02d'%i for i in (3,4,5,6,7,10)],FILL.tolist()))
# Existing 155 g retained coating in the stage specification, split by face.
LIMIT=155./8
N=10
CP=3.60
NAMES=['ENFry%02d'%i for i in range(4)]


class Wash:
    def __init__(self):
        c=np.r_[0.,FILL.cumsum()]
        a=np.linspace(0.,FILL.sum(),N+1)
        self.cells=np.maximum(0.,np.minimum(a[1:,None],c[None,1:])-np.maximum(a[:-1,None],c[None,:-1]))
        self.absorbed=np.zeros((4,2,len(FILL)))
        self.excess=np.zeros_like(self.absorbed)
        self.dipped=np.zeros((4,2))
        self.drained=np.zeros((4,2))
        self.count=0
        self.path=0.
        self.cv=self.uniformity()
        self.prev=None
        self.depth=self.height()
        self.active=None
        self.height_prev=None
        self.v_prev=None
        self.errors=set()

    def uniformity(self):
        shares=self.cells/self.cells.sum(axis=1,keepdims=True)
        return float((shares.std(axis=0)/shares.mean(axis=0)).max())

    def height(self):
        return float(self.cells.sum()*.001/(RHO*AREA))

    def residue(self):
        return float(np.abs(self.cells.sum(axis=0)+(self.absorbed+self.excess).sum(axis=(0,1))-FILL).max())

    def covered(self,i,j):
        return self.absorbed[i,j].sum()>LIMIT-.005 and self.dipped[i,j]>.25

    def prepared(self,i):
        return (all(self.covered(i,j) and self.drained[i,j]>=.3 for j in (0,1))
                and float(self.excess[i].sum())<.05)

    def advance(self,row,dt):
        if self.count==8 and self.active is None:
            return
        tools=row['tools']
        w,u=tools[WHISK],tools[BOWL]
        origin=np.array(u['xyz_m'])
        r=Rotation.from_quat(u['quat']).as_matrix()
        if (r[2,2]<.98 or np.linalg.norm(origin-np.asarray(CENTER))>.025):
            self.errors.add('wash_vessel_displaced')
        wp=np.subtract(w['xyz_m'],origin)@r
        fixture=row.get('fixture')
        h=self.height()
        self.depth=h
        # The whisk cage extends 9 mm below its center. The bowl opening
        # limits where measured tangential motion can exchange material.
        if (dt and self.prev is not None and fixture and fixture['body']==WHISK
                and fixture['peak_N']>.01 and hypot(*wp[:2])<.036 and wp[2]>.008
                and Rotation.from_quat(w['quat']).as_matrix()[2,2]>.92):
            dx=hypot(*(wp[:2]-self.prev[:2]))
            if dx>.02:
                self.errors.add('whisk_pose_jump')
            else:
                travel=dx*min(1.,max(0.,(h+.009-wp[2])/.012))
                if travel>1.e-6:
                    self.path+=travel
                    theta=atan2(wp[1],wp[0])
                    weight=.78+.22*np.cos(np.arange(N)*(2*pi/N)-theta)
                    fraction=.45*(-np.expm1(-20.*travel*weight))
                    flux=(np.roll(self.cells,-1,axis=0)-self.cells)*fraction[:,None]
                    self.cells+=flux-np.roll(flux,1,axis=0)
                    self.cv=self.uniformity()
        self.prev=wp
        idx=row.get('seal_id')
        if idx is None:
            if self.active is not None:
                self.errors.add('undrained_release')
            return
        if idx not in range(4) or not row['seal_alignment'] or not fixture or fixture['body']!='ENTurner':
            return
        p=row['pieces'][idx+1]
        local=np.subtract(p['xyz'],origin)@r
        nz=float((r.T@Rotation.from_quat(p['quat']).as_matrix())[2,2])
        j=int(nz<0)
        low=local[2]-.032
        if self.active is not None and self.active!=(idx,j):
            self.errors.add('wet_turn_without_drain')
        if abs(nz)<.96 or hypot(*local[:2])>.009:
            if self.active is not None:
                self.errors.add('wet_departure')
            return
        if low<-.0005:
            self.errors.add('wash_floor_penetration')
            return
        # Gravity in the accelerating local frame. Use consecutive measured
        # heights only while the same face is ascending over the dish.
        a=0.
        if self.active==(idx,j) and dt and self.height_prev is not None:
            v=(low-self.height_prev)/dt
            if self.v_prev is not None:
                a=(v-self.v_prev)/dt
            self.v_prev=v
        else:
            self.v_prev=None
        self.height_prev=low
        if low<h:
            if self.cv>.18:
                self.errors.add('unmixed_dip')
            if self.prepared(idx):
                self.errors.add('repeated_dip')
            # The portion displaces an equal volume. Underside pad area is
            # excluded from capillary uptake when the second face is down.
            self.depth=(h*AREA-BREAD_AREA*low)/(AREA-BREAD_AREA)
            immersion=min(1.,(self.depth-low)/.002)
            if self.depth>.046:
                self.errors.add('dish_overflow')
            self.active=(idx,j)
            self.dipped[idx,j]+=dt
            self.drained[idx,j]=0.
            flow=dt*34.*immersion*(1.-j*pi*.008**2/BREAD_AREA)
            dg=min(max(0.,LIMIT-self.absorbed[idx,j].sum()),flow)
            drain=min(max(0.,.7-self.excess[idx,j].sum()),flow*.15)
            concentration=self.cells.sum(axis=0)/self.cells.sum()
            self.absorbed[idx,j]+=dg*concentration
            self.excess[idx,j]+=drain*concentration
            self.cells*=1.-(dg+drain)/self.cells.sum()
            self.depth=(self.height()*AREA-BREAD_AREA*low)/(AREA-BREAD_AREA)
        elif self.active==(idx,j) and low>h+.005:
            # Gravity drainage returns unbound wash to the source dish while
            # the sandwich remains above the opening and the lower face is down.
            self.drained[idx,j]+=dt
            rate=9.*min(1.8,max(.2,1.+a/9.81))
            drop=self.excess[idx,j]*(-np.expm1(-rate*dt))
            self.excess[idx,j]-=drop
            self.cells+=drop/N
            self.depth=self.height()
            if self.drained[idx,j]>=.3 and self.excess[idx,j].sum()<.025:
                self.active=None
        self.count=int(np.sum((self.absorbed.sum(axis=-1)>LIMIT-.005) &
                              (self.dipped>.25) & (self.drained>=.3) &
                              (self.excess.sum(axis=-1)<.025)))
        if self.residue()>1.e-7:
            self.errors.add('wash_mass_error')

    def snapshot(self):
        return dict(egg_mix_cv=self.cv,whisk_path_m=self.path,coated_faces_count=self.count,
                    wet_g=self.absorbed.sum(axis=-1).tolist(),excess_g=float(self.excess.sum()),
                    exposure_s=self.dipped.tolist(),drain_s=self.drained.tolist(),
                    bowl_g=float(self.cells.sum()),surface_m=self.depth,mass_residual_g=self.residue())


def install(stage,usd_only):
    from ..bodies import saucer,vectors
    from .kitchen import cylinder,loft
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom
    from .fry_skin import configure
    saucer(stage,BOWL,CENTER,.064,.047,usd_only)
    # A short handheld whisk with folded steel loops around a palm handle.
    from robokitchen.english.cook.bridge.mesh import _surface
    arrays=[loft([(.005,.008),(.006,.011),(.013,.017),(.013,.028),(.010,.033),(.005,.035)])]
    for a in np.arange(6)*pi/6:
        u=np.array([cos(a),sin(a),0.])
        v=np.array([-sin(a),cos(a),0.])
        loop=[]
        for t in np.linspace(0.,2.*pi,28):
            w=u*cos(t)+np.array([0.,0.,sin(t)])
            base=.018*cos(t)*u+[0.,0.,.004+.012*sin(t)]
            loop.append([base+.001*(w*cos(q)+v*sin(q)) for q in np.arange(8)*pi/4])
        arrays.append(_surface(np.array(loop)))
    offsets=np.cumsum([0]+[len(v) for v,_ in arrays[:-1]])
    verts=np.vstack([v for v,_ in arrays])
    tris=np.vstack([f+k for (_,f),k in zip(arrays,offsets)])
    obj=body(stage,WHISK,PARK,np.eye(3),WHISK_KG,
             [cylinder(.019,-.009,.016),cylinder(.013,.016,.035)],(verts,tris))
    colors=np.tile([.39,.50,.56],(len(verts),1))
    colors[:len(arrays[0][0])]=[.64,.164,.043]
    UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(colors))
    configure(obj,usd_only)
    if not usd_only:
        from pxr import PhysxSchema as X
        X.PhysxCollisionAPI.Apply(obj.GetChild('shape_1')).CreateContactOffsetAttr(.0003)
    mesh=UsdGeom.Mesh.Define(stage,'/World/'+BOWL+'/ENWashSurface')
    mesh.CreateDoubleSidedAttr().Set(True)
    mesh.CreateSubdivisionSchemeAttr().Set('none')
    return mesh


def paint(mesh,model):
    from ..surface import upload
    from robokitchen.english.cook.bridge.mesh import _surface
    count=N*8
    a=np.arange(count)*2*pi/count
    radius=np.linspace(1.,.015,9)[:,None]*R
    level=model.depth+.00055*((radius/R)**20)-.00005+np.zeros_like(a)
    v,f=_surface(np.stack((radius*np.cos(a),radius*np.sin(a),level),axis=2))
    tint=np.array([[.99,.634,.087],[.99,.946,.844],[.979,.955,.897],
                   [.365,.133,.039],[.71,.355,.072],[.95,.983,.945]])
    rgb=model.cells@tint/model.cells.sum(axis=1,keepdims=True)
    upload(mesh,v,f[:2*(len(radius)-1)*count],np.tile(rgb.repeat(8,axis=0)**2.2,(len(radius),1)))
    return dict(wash_g=float(model.cells.sum()),egg_mix_cv=model.cv,faces_coated=model.count)


def whisk(t):
    from ..plans.oven import TrayGrip
    g=TrayGrip(t,WHISK,WHISK_KG,.019)
    g.record=lambda:dict(body=WHISK,peak_N=g.peak,cap_N=g.cap,force_N=g.net/g.n,moment_Nm=g.torque/g.n)
    g.move(t,[np.r_[g.goal[:2],1.057],np.r_[t.pos(BOWL)[:2],1.057],t.pos(BOWL)+[0.,0.,.014]],'dip_whisk')
    for k in range(5):
        for j in range(100):
            angle=2.*pi*(j+1)/25.
            g.goal=t.pos(BOWL)+[.025*cos(angle),.025*sin(angle),.014]
            t.tick('whisk_eggs',g)
        if t.plan.model.wash.cv<=.14:
            break
    t.capture('egg_whisk','wash')
    g.move(t,[np.r_[g.goal[:2],1.057],np.r_[PARK[:2],1.057],np.array(PARK)],'return_whisk')
    t.wait(.35,'whisk_free')
    if t.plan.model.wash.cv>.18:
        raise RuntimeError('unmixed egg wash')


def dip(pad,i):
    t=pad.t
    wash=t.plan.model.wash
    at=t.pos(BOWL)
    high=np.r_[at[:2],t.plan.transit]
    pad.go('to_wash',high)
    for j in range(2):
        if j:
            pad.go('dip_invert',high,2.8,pi)
            pad.pause('dip_inverted',.45)
        # The pad is under the second face. Keep 0.7 mm clearance to the bowl.
        target=t.pos(BOWL)+[0.,0.,.0032 if j else .071]
        pad.go('dip_second' if j else 'dip_first',target)
        for _ in range(45):
            if wash.covered(i,j):
                break
            pad.pause('surface_intake',.05)
        if not wash.covered(i,j):
            raise RuntimeError(f'incomplete coating unit {i} face {j}')
        t.capture(f'wet{i}_{j}','wash')
        if hasattr(t.plan,'slab'):
            # A 13 mm stroke keeps the loaded face clear of the bath and
            # transmits acceleration only through the breakaway pad.
            pad.go('raise_to_drain',target+[0.,0.,.047],.39)
            for _ in range(2):
                pad.go('shake_excess',target+[0.,0.,.034],.25)
                pad.go('shake_excess',target+[0.,0.,.047],.25)
            if not t.plan.shake.shaken[i,j]:
                raise RuntimeError(f'missing measured shake unit {i} face {j}')
        else:
            pad.go('raise_to_drain',target+[0.,0.,.060])
        pad.pause('drain_excess',.65)
        pad.go('wash_clear',high)
    if not wash.prepared(i):
        raise RuntimeError(f'undrained coating unit {i}')
    pad.go('wash_upright',high,2.8,0.)
    pad.pause('wash_stable',.35)
