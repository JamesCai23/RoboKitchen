"""03C2. One measured 60 ml oil charge released above a hot pan."""
from math import pi,exp,sqrt
import numpy as np
from scipy.spatial.transform import Rotation

BOTTLE='ENCanola'
PARK=(-1.665,-1.594,.961)
MASS=.191
TIP=.063
CHARGE_ML=60.
G_ML=.92
L08=dict(id='03C2.L08',quantity_ml=CHARGE_ML,mass_g=CHARGE_ML*G_ML)
CAP=4.9
# Inverted self-closing spout and a vent. Effective outlet and discharge
# coefficient are approximations, not calibrated on a particular bottle.
RADIUS=.0035
AREA=pi*.023**2


def outlet(ml,nz):
    if ml<=0. or nz>=-.976:
        return 0.,0.
    jet=sqrt(2.*9.81*(-nz)*(.012+ml*1.e-6/AREA))
    strength=min(1.,(-nz-.976)/.016)
    return .60*jet*pi*RADIUS**2*1.e6*strength,jet


class Pour:
    def __init__(self):
        self.left=CHARGE_ML
        self.land=self.lost=0.
        self.queue=[]
        self.prev=None
        self.first_C=None
        self.errors=set()
        self.rate=0.

    def step(self,row,oil,dt):
        self.rate=0.
        if not self.left and not self.queue:
            return
        # Each parcel retains the measured nozzle velocity plus the
        # internal discharge speed. Resolve its crossing of the pan plane.
        center=np.asarray(row['pan_xyz'])
        axis=Rotation.from_quat(row['tools']['FryPan']['quat']).as_matrix()[:,2]
        pending=[]
        for x,v,ml in self.queue:
            dx=v*dt+[0.,0.,-4.905*dt**2]
            y=x+dx
            h=(x-center)@axis-oil.level
            dh=dx@axis
            if h>=0. and h+dh<=0.:
                point=x+dx*(h/max(-dh,1.e-10))-center
                offset=point-(point@axis)*axis
                if np.linalg.norm(offset)<oil.r-.002 and axis[2]>.97:
                    self.land+=ml
                    # Incoming fluid carries zero sensible heat relative
                    # to ambient. Conserve the energy already in the film.
                    old=oil.g
                    oil.g+=ml*G_ML
                    oil.C=22.+(oil.C-22.)*old/oil.g
                else:
                    self.lost+=ml
            elif y[2]<center[2]-.05:
                self.lost+=ml
            else:
                pending.append((y,v-[0.,0.,dt*9.81],ml))
        self.queue=pending
        bottle=row['tools'][BOTTLE]
        r=Rotation.from_quat(bottle['quat']).as_matrix()
        tip=np.asarray(bottle['xyz_m'])+r[:,2]*TIP
        speed=(tip-self.prev)/dt if dt and self.prev is not None else np.zeros(3)
        self.prev=tip
        if np.linalg.norm(speed)>1.20:
            self.errors.add('oil_nozzle_jump')
        flow,jet=outlet(self.left,r[2,2])
        if flow and dt>0.:
            fixture=row.get('fixture') or {}
            if fixture.get('body')!=BOTTLE or not .01<fixture['peak_N']<=CAP+.0001:
                self.errors.add('uncontrolled_oil_pour')
            if self.first_C is None:
                self.first_C=row['pan_C']
            if row['pan_C']<95.:
                self.errors.add('oil_before_preheat')
            sent=min(self.left,dt*flow)
            self.rate=sent/dt
            self.left-=sent
            self.queue.append((tip.copy(),speed+r[:,2]*jet,sent))
        if self.lost>.05:
            self.errors.add('oil_missed_pan')

    def snapshot(self):
        airborne=sum(x[2] for x in self.queue)
        return dict(remaining_ml=self.left,arrived_ml=self.land,lost_ml=self.lost,
                    airborne_ml=airborne,rate_ml_s=self.rate,first_pan_C=self.first_C,
                    residual_ml=self.left+self.land+self.lost+airborne-CHARGE_ML)

    def valid(self):
        return (not self.errors and self.first_C is not None and self.first_C>=95. and
                self.land>=CHARGE_ML-.05 and not self.queue and self.left<=.001)


def install(stage,usd):
    from pxr import UsdGeom
    from .fry_skin import configure
    from .kitchen import cylinder,loft
    from ..bodies import vectors
    from robokitchen.english.cook.bridge.native import body
    profile=[(.021,-.047),(.025,-.044),(.025,-.037),(.024,-.035),(.025,-.029),
             (.025,.024),(.024,.026),(.025,.027),(.025,.035),(.011,.045),(.011,.052),
             (.006,.055),(.004,TIP)]
    v,f=loft(profile)
    obj=body(stage,BOTTLE,PARK,np.eye(3),MASS,[cylinder(.025,-.047,.035),
             cylinder(.011,.035,.052),cylinder(.006,.052,TIP)],(v,f))
    color=np.tile([.58,.34,.034],(len(v),1))
    color[v[:,2]>.044]=[.041,.101,.041]
    color[(v[:,2]>.023)&(v[:,2]<.028)]=[.98,.754,.131]
    UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(color))
    configure(obj,usd)
    if not usd:
        from pxr import PhysxSchema as X
        for i in (1,2):
            X.PhysxCollisionAPI.Apply(obj.GetChild(f'shape_{i}')).CreateContactOffsetAttr(.0003)
    mesh=UsdGeom.Mesh.Define(stage,'/World/'+BOTTLE+'/ENOilStream')
    mesh.CreateSubdivisionSchemeAttr().Set('none')
    mesh.CreateDoubleSidedAttr().Set(True)
    mesh.CreateDisplayColorPrimvar('vertex')
    mesh.MakeInvisible()
    return mesh


def paint(t,mesh,flow):
    from ..surface import upload
    from robokitchen.english.cook.bridge.mesh import _surface
    if not flow.queue:
        if mesh.GetVisibilityAttr().Get()!='invisible':
            mesh.MakeInvisible()
    elif t is not None:
        p,r=t.k.read(BOTTLE)
        # Reconstruct each segment using the measured flux at its outlet.
        rings=[];faces=[]
        a=np.arange(16)*2.*pi/16.
        plane=np.c_[np.cos(a),np.sin(a),np.zeros(16)]
        for x,v,ml in flow.queue:
            end=x+v*.05-[0.,0.,.0122625]
            radius=np.sqrt(ml*1.e-6/(pi*max(.003,np.linalg.norm(end-x))))
            w,f=_surface(np.array([x+plane*radius,end+plane*radius]))
            faces.append(f+sum(len(q) for q in rings))
            rings.append((w-p)@r)
        w=np.vstack(rings)
        upload(mesh,w,np.vstack(faces),np.tile([.63,.42,.055],(len(w),1)))
        mesh.MakeVisible()
    return dict(oil_dispensed_ml=flow.land)


def dispense(t):
    from ..wet.utensil import Guide
    state=t.plan.model.pour
    if state.left!=CHARGE_ML or t.temp()<95.:
        raise RuntimeError('oil requires full dispenser and heated pan')
    g=Guide(t,BOTTLE,MASS,[0.,0.,-.008],[.021,.021,.038],CAP)
    home=np.r_[PARK[:2],1.186]
    g.go(t,'oil_lift',home,np.eye(3),speed=.23)
    ctr=t.center()
    waypoint=np.r_[ctr[:2],home[2]]
    center=ctr+[0.,0.,.135]
    g.go(t,'oil_approach',waypoint)
    g.go(t,'oil_lower',center,speed=.18)
    g.go(t,'oil_tip',center,Rotation.from_rotvec([pi,0.,0.]).as_matrix(),duration=2.75)
    for i in range(150):
        if i==23:
            t.capture('oil_stream','pan')
        if not state.left and not state.queue:
            break
        g.pause(t,'oil_pour',.05)
    if not state.valid():
        raise RuntimeError('unwitnessed hot pan oil charge '+str(state.snapshot()))
    g.go(t,'oil_close',center,np.eye(3),duration=2.75)
    g.go(t,'oil_lift',waypoint,speed=.18)
    g.go(t,'oil_return',home)
    g.go(t,'oil_release',PARK,speed=.22)
    t.wait(.6,'oil_park')
    t.capture('pan_film','pan')
