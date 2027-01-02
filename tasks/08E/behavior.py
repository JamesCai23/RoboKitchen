"""08E dry20. Private physical station. The mobile robot alone issues actuator targets."""
from __future__ import annotations
import math
import importlib
import sys
import shutil
from pathlib import Path
from types import ModuleType
import numpy as np
from pxr import UsdPhysics as P, UsdGeom, Usd, PhysicsSchemaTools as PS, Vt


class Touch:
    """Independent native contact channel. Neither task state nor force labels gate collection."""
    def __init__(self,sim):
        self.cache={}
        self.events=[]
        self.error=None
        self.sub=sim.subscribe_contact_report_events(self.collect)
        if self.sub is None:raise RuntimeError('no PhysX contact stream')

    def path(self,key):
        if key not in self.cache:self.cache[key]=str(PS.intToSdfPath(key)) if key else ''
        return self.cache[key]

    def collect(self,headers,points):
        try:
            for h in headers:
                if not h.num_contact_data:continue
                a,b=self.path(h.actor0),self.path(h.actor1)
                if not (a.startswith('/World/robot_') or b.startswith('/World/robot_')):continue
                u,v=self.path(h.collider0),self.path(h.collider1)
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    p=points[i]
                    x=p.position
                    q=p.impulse
                    self.events.append((u,v,[x[0],x[1],x[2]],None,[q[0],q[1],q[2]],float(p.separation)))
        except Exception as e:self.error=e

    def take(self):
        if self.error:raise self.error
        events,self.events=self.events,[]
        return events

def interactions(rows,paths):
    # Preserve signed contact vectors for auditing. Count either collider
    # order once. Only contacts with the mobile robot contribute to assist_N.
    paths=tuple(paths)
    events=[]
    total=0.
    for row in rows:
        for contact in row['contacts']:
            a,b,pos,normal,impulse,gap=contact[-6:]
            if not (a.startswith('/World/robot_') or b.startswith('/World/robot_')):
                continue
            task=b if a.startswith('/World/robot_') else a
            if not any(task==p or task.startswith(p+'/') for p in paths):
                continue
            J=math.hypot(*impulse)
            if not math.isfinite(gap+J):
                raise ValueError('invalid robot contact')
            if J>0.:
                total+=J
                events.append(dict(step=row['step'],pair=[a,b],point_m=list(pos),impulse_Ns=list(impulse),gap_m=float(gap)))
    return events,total/.05


def snapshot(data):
    # Freeze this observation before the native solver mutates its arrays.
    if isinstance(data,dict):
        return {str(k):snapshot(v) for k,v in data.items()}
    if isinstance(data,(tuple,list)):return [snapshot(v) for v in data]
    if isinstance(data,np.ndarray):return snapshot(data.tolist())
    if isinstance(data,np.generic):data=data.item()
    if isinstance(data,float) and not math.isfinite(data):raise ValueError('nonfinite sensor reading')
    return data

def native(host):
    payload=Path(host.payload)

    task=payload/'task'

    if True:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_08E_644'
        if ns not in sys.modules:
            pkg=ModuleType(ns)
            pkg.__path__=[str(task)]
            pkg.__file__=str(task/'__init__.py')
            sys.modules[ns]=pkg
        elif sys.modules[ns].__path__!=[str(task)]:raise RuntimeError('mixed task versions')
        def load(m):return importlib.import_module(ns+'.'+m)
    return load


class Adapter:
    substeps=1
    steps_per_tick=2

    def __init__(self,host):
        self.host=host
        if host.task!='08E':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('plant')
        for p in host.stage.Traverse():
            if p.HasAPI(P.RigidBodyAPI):
                rb=P.RigidBodyAPI(p)
                if rb.GetKinematicEnabledAttr().Get() and rb.GetStartsAsleepAttr().Get():
                    rb.CreateStartsAsleepAttr(False)
        self.tick=self.n=0
        self.pending=False
        self.display=-1
        self.state=self.meter=self.touch=self.pcm=self.packet=None
        self.rows=[]
        self.hand=[]
        self.ears=[]

    def start(self):
        if self.state is not None:raise RuntimeError('repeated attach')
        self.touch=Touch(self.host.sim)
        self.attach()
        self.commit()

    def commit(self):
        self.contacts,self.assist=interactions(self.hand,self.paths)
        pkt=self.project()
        pkt.update(tick=self.tick,robot_contacts=self.contacts,assist_N=self.assist)
        if self.ears:pkt['ears_m']=self.ears
        self.packet=snapshot(pkt)

    def before(self,dt):
        if (self.host.tick!=self.tick or self.pending or self.state is None
                or len(self.rows)>=self.steps_per_tick or not math.isclose(dt,1/(20*self.steps_per_tick))):
            raise RuntimeError('bad control clock')
        self.pending=True
        self.passive(len(self.rows),dt)

    def after(self,dt):
        if not self.pending or not math.isclose(dt,1/(20*self.steps_per_tick)):
            raise RuntimeError('unpaired fetch')
        self.n+=1
        self.hand.append(dict(step=self.n,contacts=self.touch.take()))
        self.rows.append(self.observe(len(self.rows),dt))
        base,U=self.host.base_pose()
        self.ears.append(base+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@U.T)
        self.pending=False

    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or self.n!=self.host.tick*self.steps_per_tick:
            raise RuntimeError('incomplete tick')
        self.tick=self.host.tick
        self.commit()
        pcm=self.listen()
        self.pcm=np.frombuffer(pcm,dtype='<i2').reshape(2400,2).copy()
        self.rows.clear()
        self.ears.clear()
        self.hand.clear()

    def ready(self):
        if self.packet is None or self.pending or self.rows or self.host.tick!=self.tick:
            raise RuntimeError('uncommitted sensor data')

    def measure(self):
        self.ready()
        return {'physical':self.packet}

    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.publish()
            self.display=self.tick

    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('no complete audio interval')
        return self.pcm

    def close(self):
        if self.touch is not None:self.touch.sub=None
        if self.state is not None:self.release()
        self.touch=self.state=self.meter=None

    def install(self):
        from pxr import PhysxSchema as X
        s=self.host.stage
        c=self.code
        self.paths=[c.PATH[k] for k in c.NAMES]
        for k in c.NAMES:
            p=s.GetPrimAtPath(c.PATH[k])
            if P.RigidBodyAPI(p).GetKinematicEnabledAttr().Get():raise RuntimeError('kinematic '+k)
            X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0)
            body=X.PhysxRigidBodyAPI.Apply(p)
            body.CreateSleepThresholdAttr(0)
            body.CreateSolverPositionIterationCountAttr(12)
            body.CreateSolverVelocityIterationCountAttr(4)
            if k not in c.VALVES:body.CreateEnableCCDAttr(True)
            body.CreateLinearDampingAttr(.015)
            body.CreateAngularDampingAttr(18. if k in c.VALVES else .15)
        for p in s.Traverse():
            if p.HasAPI(P.CollisionAPI) and not str(p.GetPath()).startswith('/World/robot_'):
                col=X.PhysxCollisionAPI.Apply(p)
                col.CreateContactOffsetAttr(.00045)
                col.CreateRestOffsetAttr(0.)
            if p.IsA(P.Scene):X.PhysxSceneAPI.Apply(p).CreateEnableCCDAttr(True)
        self.cells={}
        for i,key in enumerate(c.BOARDS):
            root=c.PATH[key]
            self.cells[root]=(i,False)
            for child in Usd.PrimRange(s.GetPrimAtPath(root)):
                if child.GetName() in ('Wet0','Wet1'):self.cells[str(child.GetPath())]=(i,True)
        self.spatial_paths=tuple(self.cells)
        self.xy=self.load('surfaces').XY

    def attach(self):
        h=self.host
        self.meter=self.code.Contacts(h.sim)
        self.state=self.code.Plant(h.stage,h.sid,h.sim,h.eng,self.meter)
        self.audio_model=self.load('sound').Sound()
        if not np.all(self.state.flow()>0):raise RuntimeError('unexpected valve reset')

    def passive(self,i,dt):
        if abs(dt-self.code.H)>1e-9:raise RuntimeError('wrong station time')
        self.state.pre((None,None),{})

    def observe(self,i,dt):
        row=self.state.post()
        row['audio']=self.audio_model.observation(self.state,row)
        return row

    def project(self):
        L=self.state
        supports={}
        for name in ('HerbBoard','MeatBoard','TallGlass','ServingDish'):
            normal=0.
            for row in self.rows:
                for a,b,ca,cb,pt,axis,J,d in row['contacts']:
                    if (name in a and 'CleanRack' in b) or (name in b and 'CleanRack' in a):
                        normal+=math.hypot(*J)
            supports[name]=normal/.05
        return dict(values=L.values(),pose=L.p,rotation=L.r.as_quat(),ledger_ml=L.ledger,
                    supply_ml_s=L.flow(),temperature_C=L.temps,rack_N=supports,
                    support_N=min(supports.values()),wet_ml=L.material.wet.sum(axis=(1,2)))

    def surface(self):
        self.ready()
        L=self.state
        T={p:273.15+float(L.temperature(k)) for k,p in self.code.PATH.items()}
        T.update({'/World/Jet'+str(i):273.15+v for i,v in enumerate(L.supply)})
        for p,(i,film) in self.cells.items():
            T[p]=273.15+float((L.material.film_C if film else L.material.surface_C)[i].mean())
        return T

    def surface_at(self,path,xyz):
        self.ready()
        i,film=self.cells[path]
        L=self.state
        local=L.r[i].inv().apply(np.asarray(xyz)-L.p[i])
        face=(local[:,2]<0).astype(int)
        ix=np.rint((local[:,0]-self.xy[0,0])/(self.xy[1,0]-self.xy[0,0])).astype(int).clip(0,7)
        iy=np.rint((local[:,1]-self.xy[0,1])/.0295).astype(int).clip(0,3)
        return 273.15+(L.material.film_C if film else L.material.surface_C)[i,face,iy*8+ix]

    def publish(self):self.state.sync_visual()
    def listen(self):return self.audio_model.render([r['audio'] for r in self.rows])
    def release(self):self.meter.subscription=None
