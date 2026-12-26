"""Microwave response driven exclusively by measured poses and contact data.

Power is a virtual actuator model, not a physical mains meter.
The lumped absorption and latent heat coefficients are explicit assumptions.
A second heating pulse requires a measured stir to reset the interval clock.
"""
from math import atan2,degrees,dist,hypot
import numpy as np
from scipy.spatial.transform import Rotation
from .micro_site import CASE,DOOR,DIAL,HINGE,POWER,PLATE,BOWL

STIR='ENChocolatePaddle'
PARK=np.array([-.094,-1.600,.918])
CHUNKS=tuple('ENMousse0_%02d'%i for i in range(15))
NOMINAL=680.
EFFICIENCY=.49
CAPACITY=10.*1.80
MELT_J=10.*32.
BOWL_CAPACITY=255.*.84
STATE_KEYS=('door_deg','dial_deg','interlocked','bowl_seated','loaded_count','power_W',
            'energy_J','absorbed_J','max_microwave_interval_s','chocolate_C',
            'chocolate_liquid_frac','stir_travel_m','stirs','stir_contacts')


def pose(row,n):
    a=row['tools'][n]
    q=a['quat']
    if abs(hypot(*q)-1.)>.0001:
        raise ValueError('invalid orientation '+n)
    return np.asarray(a['xyz_m']),Rotation.from_quat(q).as_matrix()


def hit(row,a,b):
    return row['contacts_Ns'].get('/'.join(sorted((a,b))),0.)>1.e-9


def interlocks(row):
    p,r=pose(row,CASE)
    door,D=pose(row,DOOR)
    dial,W=pose(row,DIAL)
    bowl,B=pose(row,BOWL)
    a=r.T@D
    b=r.T@W
    door_deg=degrees(atan2(a[1,0],a[0,0]))
    dial_deg=degrees(atan2(b[0,2],b[2,2]))
    joint_ok=(dist(r.T@(door-p),HINGE)<.003 and dist(r.T@(dial-p),POWER)<.002
              and a[2,2]>.999 and b[1,1]>.999 and -95.<door_deg<2. and -2.<dial_deg<92.)
    key='/'.join(sorted((CASE,BOWL)))
    impulse,point=row['contacts'].get(key,(0.,None))
    plate=r.T@(bowl-p)-PLATE
    contact=(impulse>1.e-9 and hit(row,CASE,BOWL) and point is not None and
             abs((r.T@(np.asarray(point)-p))[2]-PLATE[2])<.0025)
    seated=bool(contact and hypot(*plate[:2])<.032 and abs(plate[2]-.005)<.003
                and (r.T@B)[2,2]>.985)
    loaded=[]
    for q in row['pieces'][:15]:
        x,y,z=B.T@(np.asarray(q['xyz'])-bowl)
        loaded.append(bool(hypot(x,y)<.075 and .002<z<.084))
    interlocked=bool(joint_ok and abs(door_deg)<.75 and seated and len(loaded)==15 and all(loaded))
    # Detached visual controls, lost plate support or an ajar door fail closed.
    power=NOMINAL*min(1.,max(0.,(dial_deg-2.)/88.)) if interlocked else 0.
    return dict(door_deg=door_deg,dial_deg=dial_deg,joint_ok=bool(joint_ok),
                interlocked=interlocked,bowl_seated=seated,loaded_count=sum(loaded),
                power_W=power),loaded


class Chamber:
    def __init__(self):
        self.last=None
        self.temp=np.full(15,22.)
        self.liquid=np.zeros(15)
        self.bowl_C=22.
        self.energy=self.absorbed=self.ambient=0.
        self.seconds=self.peak=0.
        self.disabled=False
        self.tool_start=None
        self.travel=0.
        self.mixed=set()
        self.stirs=0
        self.touched=set()
        self.heat_J=0.
        self.intervals=[]
        self.interval_open=False

    def advance(self,row):
        t=row['t']
        if self.last is None and t!=0:
            raise ValueError('missing reset')
        dt=t-self.last if self.last is not None else 0.
        if self.last is not None and abs(dt-.05)>1.e-5:
            raise ValueError('20 Hz clock required')
        self.last=t
        gate,loaded=interlocks(row)
        if gate['dial_deg']<=2.:
            self.disabled=False
        elif not gate['interlocked']:
            self.disabled=True
        if self.disabled:
            gate['power_W']=0.
        watt=gate['power_W']
        if watt>0:
            self.seconds+=dt
            self.peak=max(self.peak,self.seconds)
            self.travel=0.
            self.mixed.clear()
            if not self.interval_open:
                self.intervals.append([t,t])
            self.interval_open=True
            self.intervals[-1][1]=t
        else:
            self.interval_open=False
        paddle,_=pose(row,STIR)
        bowl,B=pose(row,BOWL)
        tip=B.T@(paddle-bowl)
        touched={i for i,n in enumerate(CHUNKS) if hit(row,n,STIR)}
        fixture=row.get('fixture') or {}
        if (self.tool_start is not None and not watt and gate['door_deg']<-65.
            and not gate['bowl_seated'] and fixture.get('body')==STIR and fixture.get('peak_N',0.)>0
            and hypot(*tip[:2])<.060 and .002<tip[2]<.062 and touched):
            ds=dist(tip[:2],self.tool_start[:2])
            if ds<.020:
                self.travel+=ds
                self.mixed.update(touched)
                self.touched.update(touched)
                if self.travel>=.06 and len(self.mixed)>=3 and self.seconds>0:
                    self.stirs+=1
                    self.seconds=0.
        self.tool_start=tip
        input_J=watt*dt
        self.energy+=input_J
        self.heat_J=input_J*EFFICIENCY
        self.absorbed+=self.heat_J
        # Volumetric source tied to the loaded food only. Conductive transfer
        # is symmetric. Separate capacitive ceramic bowl and ambient sinks.
        q=np.full(15,self.heat_J/15.)
        bowl_J=0.
        air=dt*.55*(self.bowl_C-22.)
        bowl_J-=air
        for i,n in enumerate(CHUNKS):
            if hit(row,n,BOWL):
                flow=dt*.18*(self.temp[i]-self.bowl_C)
                q[i]-=flow
                bowl_J+=flow
            loss=dt*.032*(self.temp[i]-22.)
            q[i]-=loss
            air+=loss
            for j in range(i):
                if hit(row,n,CHUNKS[j]):
                    flow=dt*.15*(self.temp[i]-self.temp[j])
                    q[i]-=flow
                    q[j]+=flow
        self.bowl_C+=bowl_J/BOWL_CAPACITY
        self.ambient+=air
        h=(self.temp-32.)*CAPACITY+self.liquid*MELT_J+q
        self.liquid=np.clip(h/MELT_J,0.,1.)
        self.temp=32.+(h-self.liquid*MELT_J)/CAPACITY
        residual=(np.sum((self.temp-22.)*CAPACITY+self.liquid*MELT_J)+
                  (self.bowl_C-22.)*BOWL_CAPACITY+self.ambient-self.absorbed)
        return dict(**gate,fault_latched=self.disabled,energy_J=self.energy,
                    absorbed_J=self.absorbed,unabsorbed_J=self.energy-self.absorbed,
                    balance_error_J=float(residual),max_microwave_interval_s=self.peak,
                    chocolate_C=float(self.temp.mean()),min_chocolate_C=float(self.temp.min()),
                    chocolate_liquid_frac=float(self.liquid.mean()),bowl_C=self.bowl_C,
                    stir_travel_m=self.travel,stirs=self.stirs,stir_contacts=len(self.touched))


def install_paddle(stage,usd_only=False):
    from pxr import UsdGeom
    from ..bodies import vectors
    from .kitchen import loft,cylinder
    from robokitchen.english.cook.bridge.native import body
    mesh=loft([(.012,-.006),(.013,-.005),(.013,.003),(.006,.019),(.006,.116),(.004,.119)])
    obj=body(stage,STIR,PARK,np.eye(3),.055,
             [cylinder(.013,-.006,.004),cylinder(.006,.004,.119)],mesh)
    colour=np.tile([.48,.226,.067],(len(mesh[0]),1))
    UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(colour))
    if not usd_only:
        from pxr import PhysxSchema as X
        X.PhysxContactReportAPI.Apply(obj).CreateThresholdAttr(0.)
        X.PhysxRigidBodyAPI.Apply(obj).CreateSleepThresholdAttr(0.)
        for j in range(2):
            col=X.PhysxCollisionAPI.Apply(obj.GetChild('shape_'+str(j)))
            col.CreateContactOffsetAttr(.00035)
            col.CreateRestOffsetAttr(0.)
