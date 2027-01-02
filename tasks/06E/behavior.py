"""06E serve103. Private physical station. The mobile robot alone issues actuator targets."""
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
        ns='_en26_06E_644'
        if ns not in sys.modules:
            pkg=ModuleType(ns)
            pkg.__path__=[str(task)]
            pkg.__file__=str(task/'__init__.py')
            sys.modules[ns]=pkg
        elif sys.modules[ns].__path__!=[str(task)]:raise RuntimeError('mixed task versions')
        def load(m):return importlib.import_module(ns+'.'+m)
    return load


def restore_room(stage,room):
    """Restore kitchen 06 response to the robot in the session only.

    Keep all authored food interactions and the three supporting counter
    colliders. Each re-enabled room shape was disabled for every recipe item
    at reset. Explicitly preserve that exclusion for the /Kitchen group.
    """
    if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
        raise RuntimeError('session layer required')
    base=Usd.Stage.Open(str(Path(room)/'scene.usda'))
    restored=[];food=[]
    for prim in stage.Traverse():
        if not prim.HasAPI(P.CollisionAPI):continue
        path=prim.GetPath()
        enabled=P.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        if enabled and str(path).startswith('/Kitchen/'):food.append(path)
        if enabled or not str(path).startswith('/World/'):continue
        orig=base.GetPrimAtPath(path)
        if not orig or not orig.HasAPI(P.CollisionAPI) or not P.CollisionAPI(orig).GetCollisionEnabledAttr().Get():
            continue
        if UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)!=UsdGeom.Xformable(orig).ComputeLocalToWorldTransform(0):
            raise RuntimeError('moved collision geometry '+str(path))
        restored.append(path)
    if (len(restored),len(food))!=(481,59):raise RuntimeError('unexpected 06E shape count')
    room_group=P.CollisionGroup.Define(stage,'/World/Environment646')
    task_group=P.CollisionGroup.Define(stage,'/World/Tortillas646')
    for group,targets in [(room_group,restored),(task_group,food)]:
        collection=group.GetCollidersCollectionAPI()
        collection.CreateExpansionRuleAttr().Set('explicitOnly')
        collection.CreateIncludesRel().SetTargets(targets)
    room_group.CreateFilteredGroupsRel().SetTargets([task_group.GetPath()])
    for path in restored:
        if not P.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Set(True):
            raise RuntimeError('collision restore failed '+str(path))
    return list(map(str,restored))


class Adapter:
    substeps=1
    steps_per_tick=4

    def __init__(self,host):
        self.host=host
        if host.task!='06E':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('physics')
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
        self.room_shapes=restore_room(self.host.stage,self.host.room)
        self.paths=self.code.BODIES
        for path in self.paths:
            if P.RigidBodyAPI(self.host.stage.GetPrimAtPath(path)).GetKinematicEnabledAttr().Get():
                raise RuntimeError('disabled tortilla station body '+path)

    def attach(self):
        h=self.host
        self.meter=self.code.Contacts(h.sim)
        L=self.state=self.code.Plant(h.sid,h.sim,h.eng,self.meter,h.stage)
        # The selected task settles passively for 0.4 s before tick zero.
        # All bodies, including the robot, remain subject to the same solver.
        for _ in range(32):
            L.pre([])
            h.sim.simulate(self.code.H,L.step*self.code.H)
            h.sim.fetch_results()
            L.post()
        events=self.touch.take()
        if interactions([dict(step=0,contacts=events)],self.paths)[1]:
            raise RuntimeError('robot touched task items at reset')
        self.beads=self.load('surfaces').Beads(h.stage,L)
        self.synth=self.load('acoustics').synthesizer(L)
        self.groups={}
        for j,shapes in enumerate(L.site_shapes):
            for path in sorted(set(shapes)):
                name=path.split('/')[-1]
                mat=('RibFinish'+name[3:] if j else 'WebFinish'+name[3:] if name.startswith('Web') else name+'Finish')
                rough=h.stage.GetPrimAtPath('/Kitchen/'+mat+'/Surface').GetAttribute('inputs:roughness')
                self.groups[path]=(j,shapes==path,.56 if j else .34,rough)

    def passive(self,i,dt):
        self.state.pre([])
        if self.state.loads:raise RuntimeError('turner fixture active')

    def observe(self,i,dt):
        return self.state.post()

    def project(self):
        L=self.state
        v=L.values()
        # Preserve the explicit no-direct-food-force requirement.
        J=sum(math.hypot(*r['impulse_Ns']) for r in self.contacts
              if any(p.startswith('/Kitchen/Maize') for p in r['pair']))
        v['hand_food_N']=max(v['hand_food_N'],J/.05)
        return dict(values=v,zones=L.zones(),break_events=L.breaks,
                    load_N=L.food_contact,pose=L.pose,
                    temperature_C=L.temp,station_C=L.station_T,oil_g=L.oil,
                    underlap_mm=L.underlap_mm,water_g=[L.pad_water,*L.film_water],
                    native_step=L.step)

    def coverage(self,j,zone):
        L=self.state
        mass=L.water_sites[j][zone].sum()
        if j==0 and L.film_water[0]>0:mass*=max(0.,1-self.beads.condensed/L.film_water[0])
        return min(1.,mass/((.0039 if j==0 else .00965)*zone.mean()*30.))

    def publish(self):
        from pxr import Gf
        L=self.state
        self.beads.update(L)
        for j,zone,dry,rough in self.groups.values():
            ratio=L.grease[j][zone].sum()/L.reset_grease[j][zone].sum()
            rough.Set(round(float(np.clip(dry-.155*ratio-.26*self.coverage(j,zone),.065,.65)),3))
        for i,g in enumerate(L.food_oil):
            b=round(-.065*min(1.,g/.018),4)
            self.host.stage.GetPrimAtPath('/Kitchen/Grain'+str(i)+'/Rough').GetAttribute('inputs:bias').Set(Gf.Vec4f(b,b,b,0.))

    def surface(self):
        self.ready()
        L=self.state
        T={p:273.15+float(t) for p,t in zip([*self.paths,self.code.SEAT,*self.code.DISH],[*L.temp,*L.station_T])}
        for path,(j,zone,dry,rough) in self.groups.items():
            base=L.station_T[0] if j else L.temp[0]
            T[path]=273.15+base+self.coverage(j,zone)*(L.water_T[j]-base)
        T[self.code.BLADE+'/DampFilm']=273.15+L.water_T[0]
        return T

    def listen(self):return self.synth(self.rows)
    def release(self):
        self.state.break_sub=None
        self.state.body_view=self.state.sim_view=None
        self.meter.sub=None
