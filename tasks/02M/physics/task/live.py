import math
import numpy as np
from .spec import *
from . import material
from .tap import drive
BODY_INDEX={name:i for i,name in enumerate(PATHS)}
def poses(eng):
    a=[]
    for k,p in PATHS.items():
        d=eng.get_rigidbody_transformation(p)
        if not d.get('ret_val'):raise RuntimeError(p)
        t=d['position'];q=d['rotation']
        a.append([t[0],t[1],t[2],q[0],q[1],q[2],q[3]])
    return np.asarray(a)
def prepare(stage):
    from pxr import UsdPhysics,PhysxSchema
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            a=PhysxSchema.PhysxSceneAPI.Apply(prim)
            # Few moving rigid actors share a fixed kitchen. The CPU sweep
            # maintains their overlap ordering across the four substeps.
            a.CreateEnableGPUDynamicsAttr(False);a.CreateBroadphaseTypeAttr("SAP")
    for p in stage.Traverse():
        path=str(p.GetPath())
        if p.HasAPI(UsdPhysics.CollisionAPI) and (any(path.startswith('/World/'+k+'/') for k in V+['Rack','Waste','Rest']) or path.endswith('steel_bottom')):
            a=PhysxSchema.PhysxCollisionAPI.Apply(p)
            a.CreateContactOffsetAttr(.00018);a.CreateRestOffsetAttr(0.)
        if path in PATHS.values():
            if path!=LEVER:PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
            a=PhysxSchema.PhysxRigidBodyAPI.Apply(p)
            a.CreateSolverPositionIterationCountAttr(16);a.CreateSolverVelocityIterationCountAttr(4)
            if path!=LEVER:a.CreateSleepThresholdAttr(0.)
class ContactBatch:
    """Keep a step-owned vector. Its C++ source expires on the next PhysX tick.

    Integrate support impulses now, in native order. Expand positions, normals
    and the remaining impulses for the existing ordered recorder in parallel
    with the current camera submission. No contact is filtered or resampled.
    """
    __slots__=('segments','records','supports')
    def __init__(self):
        self.segments=[]
        self.records=None
        self.supports={}
    def append_report(self,headers,data,lookup):
        from omni.physx.bindings import _physx
        owned=_physx.ContactDataVector(data)
        groups=[]
        for h in headers:
            a,b=lookup(h.actor0),lookup(h.actor1)
            offset=h.contact_data_offset
            seq=range(offset,offset+h.num_contact_data)
            groups.append((a,b,seq))
            if a.startswith('/World/Rack/Slot'):
                body,target,direction=b,a,-1
            elif b.startswith('/World/Rack/Slot'):
                body,target,direction=a,b,1
            else:
                continue
            slot=target.partition('/World/Rack/Slot')[2].partition('/')[0]
            if not slot.isdigit() or not target.startswith('/World/Rack/Slot'+slot+'/'):continue
            key=(body,int(slot))
            impulse=self.supports.get(key,0.)
            if direction>0:
                for i in seq:impulse+=owned[i].impulse[2]
            else:
                for i in seq:impulse-=owned[i].impulse[2]
            self.supports[key]=impulse
        self.segments.append((groups,owned))
    def materialize(self):
        if self.records is not None:return self.records
        rows=[]
        add=rows.append
        for groups,owned in self.segments:
            for a,b,seq in groups:
                for i in seq:
                    c=owned[i]
                    p=c.position;v=c.impulse;n=c.normal
                    add([a,b,[p[0],p[1],p[2]],[v[0],v[1],v[2]],[n[0],n[1],n[2]],float(c.separation)])
        self.records=rows
        self.segments.clear()
        return rows
    def __iter__(self):
        return iter(self.materialize())

class Contacts:
    def __init__(self,sim):
        from pxr import PhysicsSchemaTools as tools
        from functools import lru_cache
        self.path=lru_cache(None)(lambda k:str(tools.intToSdfPath(k)))
        self.rows=ContactBatch();self.error=None
        self.subscription=sim.subscribe_contact_report_events(self.receive)
        if self.subscription is None:raise RuntimeError('No contact subscription')
    def receive(self,headers,data):
        try:
            self.rows.append_report(headers,data,self.path)
        except Exception as e:self.error=e
def rotation(q):
    x,y,z,w=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def bounded(v,limit):
    return v*min(1.,limit/(math.sqrt(v@v)+1e-12))
class Live:
    def __init__(self,stage,sid,sim,eng,meter):
        import carb
        from pxr import PhysicsSchemaTools
        self.stage,self.sid,self.sim,self.eng,self.meter=stage,sid,sim,eng,meter
        self.ids={k:PhysicsSchemaTools.sdfPathToInt(p) for k,p in PATHS.items()}
        self.f3=carb.Float3;self.pose=poses(eng)
        self.n=0;self.first_step=0;self.work=0;self.was=False;self.press=0;self.soil=.32;self.q=self.water=0
        self.streams=[None]*3
        self.T={k:22. for k in PATHS};self.T.update(Pulp=22.,Discharge=15.,Outlet=15.,Pour=22.)
        self.T.update({k+'Mist':self.T[k] for k in ('Discharge','Pour','Outlet')})
        self.unpack(self.pose)
        self.seeds=seeds();self.xyz=self.seeds+self.pos['Disk']
        self.load=0.
        self.gap=0;self.brush=0;self.waste=0;self.rinse=0;self.inlet=0;self.outlet=0
        material.init(self)
    def unpack(self,old):
        previous_rotation=getattr(self,'rot',None)
        self.pos={};self.vel={};self.rot={};self.omega={}
        for k,a,b in zip(PATHS,self.pose,old):
            self.pos[k]=a[:3];self.vel[k]=(a[:3]-b[:3])/H
            self.rot[k]=rotation(a[3:])
            earlier=previous_rotation[k] if previous_rotation is not None else rotation(b[3:])
            d=self.rot[k]@earlier.T
            self.omega[k]=np.array([d[2,1]-d[1,2],d[0,2]-d[2,0],d[1,0]-d[0,1]])*(.5/H)
        self.angle=math.atan2(self.rot['TapLever'][1,0],self.rot['TapLever'][0,0])
    def force(self,k,F,p,source):
        self.sim.apply_force_at_pos(self.sid,self.ids[k],self.f3(*F),self.f3(*p),'Force')
        self.forces.append([k,source,p,F])
    def pre(self,cmd):
        self.forces=[];self.meter.rows=ContactBatch()
        material.pre(self)
        for k,goal in cmd.items():
            if k=='tap':
                tau=np.clip(.018*(goal-self.angle)-.0007*self.omega['TapLever'][2],-.004,.004)
                p,f=drive(self.sim,self.sid,self.pos['TapLever'],self.angle,tau)
                self.forces.append(['TapLever','valve',p,f]);continue
            target,angle=goal[:3],goal[3] if len(goal)>3 else 0
            p=self.pos[k];v=self.vel[k]
            m=MASS[k];bias=np.array([0.,0.,9.81])
            if k=='Jug':bias[2]+=.00981*self.water/m
            if k=='Funnel':bias[2]+=.00981*self.cone/m
            F=bounded((bounded((target-p)*28,.46)-v)*70+bias,84)*m
            self.force(k,F,p,'carry')
            c,s=math.cos(angle),math.sin(angle)
            d=np.array([[1,0,0],[0,c,-s],[0,s,c]])@self.rot[k].T
            e=np.array([d[2,1]-d[1,2],d[0,2]-d[2,0],d[1,0]-d[0,1]])*.5
            tau=bounded((bounded(31*e,5)-self.omega[k])*72*INERTIA[k],.13)
            # Two couples with orthogonal lever arms.
            for r,f in [((.016,0,0),(0,tau[2]/.032,-tau[1]/.032)),((0,.016,0),(0,0,tau[0]/.032))]:
                self.force(k,f,p+r,'orient');self.force(k,np.negative(f),p-r,'orient')
    def post(self):
        if self.meter.error:raise self.meter.error
        old=self.pose;self.pose=poses(self.eng);self.unpack(old);self.n+=1
        w=0
        for k,src,p,f in self.forces:
            a=p-old[BODY_INDEX[k],:3]
            x,y,z=self.omega[k];u,v,t=a;dx,dy,dz=self.vel[k]
            w+=(f[0]*(dx+y*t-z*v)+f[1]*(dy+z*u-x*t)+f[2]*(dz+x*v-y*u))*H
        self.work+=w
        self.gap=np.linalg.norm(self.pos['Disk']-self.pos['Funnel']-self.rot['Funnel'][:,2]*SEAT)
        self.load=self.saddle_load('Existing',1)
        fields=material.advance(self)
        return dict(step=self.n-self.first_step,pose=self.pose,vel=self.vel,omega=self.omega,forces=self.forces,work=w,contacts=self.meter.rows,load=self.load,brush=self.brush,q=self.q,spill=self.spill,fields=fields)
    def saddle_load(self,body,slot):
        return self.meter.rows.supports.get((PATHS[body],slot),0.)/H
    def publish(self):
        from .wet import publish
        publish(self)
    def values(self):
        mm=lambda k,t:float(np.linalg.norm(self.pos[k]-t)*1000)
        return dict(screen_gap_mm=self.gap*1000,jug_residue_g=self.soil+self.solute,screen_pulp_g=np.count_nonzero(self.free==0)*(.66/64),rack_load_N=self.load,brush_N=self.brush,waste_g=self.waste,rinse_ml=self.rinse,test_in_ml_s=self.inlet,test_out_ml_s=self.outlet,residual_ml=self.water+self.cone,jug_slot_mm=mm('Jug',(*SLOTS[0],.856)),funnel_slot_mm=mm('Funnel',(*SLOTS[2],.807)),slot_spacing_mm=1000*min(np.linalg.norm((self.pos[k]-self.pos['Existing'])[:2]) for k in ['Jug','Funnel']),existing_shift_mm=mm('Existing',ORIG['Existing']),escaped_pulp_g=self.escaped)
