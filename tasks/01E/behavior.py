"""01E parcel107. Private physical station. The mobile robot alone issues actuator targets."""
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
    # Native accelerators write beside their source. Build only inside this trial.
    private=Path(host.root)/'solver'/'payload'/'task'
    private.mkdir(parents=True,exist_ok=False)
    for f in task.iterdir():
        if f.suffix in ('.py','.cpp','.json'):shutil.copyfile(f,private/f.name)
    task=private
    if True:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_01E_644'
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
    steps_per_tick=4

    def __init__(self,host):
        self.host=host
        if host.task!='01E':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('physical')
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
        ROOT,path,TOMATOES,EGGS,FOOD,EGG_SLEEP=(getattr(self.code,k) for k in ('ROOT','path','TOMATOES','EGGS','FOOD','EGG_SLEEP'))
        self.paths=[path(k) for k in self.code.KEYS]
        X.PhysxSceneAPI.Apply(s.GetPrimAtPath('/World/physics')).CreateEnableCCDAttr(True)
        from pxr import UsdShade
        pulp=UsdShade.Material.Define(s,ROOT+'/Materials/elastic_pulp')
        pm=P.MaterialAPI.Apply(pulp.GetPrim())
        pm.CreateStaticFrictionAttr(.44);pm.CreateDynamicFrictionAttr(.35);pm.CreateRestitutionAttr(.02)
        xp=X.PhysxMaterialAPI.Apply(pulp.GetPrim())
        xp.CreateCompliantContactStiffnessAttr(1220.);xp.CreateCompliantContactDampingAttr(2.1)
        for fruit in TOMATOES:
            UsdShade.MaterialBindingAPI.Apply(s.GetPrimAtPath(path(fruit)+'/shell_contact')).Bind(pulp,materialPurpose='physics')
        for food in (*EGGS,*TOMATOES):
            hull=X.PhysxConvexHullCollisionAPI.Apply(s.GetPrimAtPath(path(food)+'/shell_contact'))
            hull.CreateHullVertexLimitAttr(128)
        cloth=UsdShade.Material.Define(s,ROOT+'/Materials/load_bearing_canvas')
        cm=P.MaterialAPI.Apply(cloth.GetPrim());cm.CreateStaticFrictionAttr(.52);cm.CreateDynamicFrictionAttr(.41);cm.CreateRestitutionAttr(0.)
        cp=X.PhysxMaterialAPI.Apply(cloth.GetPrim());cp.CreateCompliantContactStiffnessAttr(1700.);cp.CreateCompliantContactDampingAttr(2.3)
        from physical import KEYS
        for name in KEYS:
            if name in FOOD or name in ('door','bowl'):continue
            for shape in s.GetPrimAtPath(path(name)).GetChildren():
                if shape.HasAPI(P.CollisionAPI):UsdShade.MaterialBindingAPI.Apply(shape).Bind(cloth,materialPurpose='physics')
        articulation=X.PhysxArticulationAPI.Apply(s.GetPrimAtPath(path('base')))
        articulation.CreateEnabledSelfCollisionsAttr(True)
        articulation.CreateSolverPositionIterationCountAttr(24);articulation.CreateSolverVelocityIterationCountAttr(4)
        for p in s.Traverse():
            if p.HasAPI(P.CollisionAPI) and not str(p.GetPath()).startswith("/World/robot_"):
                api=X.PhysxCollisionAPI.Apply(p);api.CreateContactOffsetAttr(.0006);api.CreateRestOffsetAttr(0.)
            if p.HasAPI(P.RigidBodyAPI) and (str(p.GetPath()).startswith(ROOT+'/') or p.GetPath().pathString=='/World/fridge'):
                X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0)
                api=X.PhysxRigidBodyAPI.Apply(p);api.CreateSleepThresholdAttr(EGG_SLEEP if p.GetName() in EGGS else 0.);api.CreateEnableCCDAttr(p.GetName() in FOOD);api.CreateSolverPositionIterationCountAttr(12);api.CreateSolverVelocityIterationCountAttr(4)
        # Import only the selected sound model, excluding RTX camera imports.
        import ast
        source=Path(self.code.__file__).with_name('sensors.py')
        tree=ast.parse(source.read_text())
        tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Sound']
        ns={'math':math,'np':np}
        exec(compile(tree,str(source),'exec'),ns)
        self.sound=ns['Sound']()

    def attach(self):
        h=self.host
        self.meter=self.code.Contacts(h.sim)
        L=self.state=self.code.Plant(h.stage,h.sid,h.sim,h.eng,self.meter,'positive')
        # The constructor requires a material variant. A neutral state turns
        # off the original controller's target / sequencing branches.
        L.phase='robot'
        L.substeps=self.code.BAG_SUB
        L.dt=.05/L.substeps

    def passive(self,i,dt):
        L=self.state
        if L.phase!='robot' or not math.isclose(L.dt,dt):raise RuntimeError('unexpected controller')
        self.applied=L.pre('inspect_hidden')
        if L.bagmass()<=5.:
            # Retain only the passive crease detents on the empty fabric.
            L.jig.before('released')
        if any(a[0] not in ('sewn gusset','gusset contact','rolling pulp','seal magnet','gasket compression') for a in self.applied):
            raise RuntimeError('unauthorized bag fixture')

    def observe(self,i,dt):
        return self.state.post(self.applied,i+1==self.steps_per_tick)

    def project(self):
        L=self.state
        items={}
        for name,zone in L.zones().items():
            kind=name.rstrip('0123456789')
            item=items[name]=dict(kind=kind,origin='bag',zone=zone,support_N=None)
            if kind=='bag_fabric':
                item['support_N']=min((s['slot_contact_N'] for s in self.rows),default=L.slot_normal)
                continue
            sleeping=L.sleeping_pairs.get(name)
            if sleeping is not None and zone.startswith('socket_'):
                if not (0<sleeping<L.steps) or any(L.velocity6[list(self.code.KEYS).index(name)]):
                    raise RuntimeError('inconsistent stable socket')
                item['sleeping_socket_step']=sleeping
                continue
            def aligned(v):
                return ('/socket' in v if kind=='egg' else v.endswith('/bowl') if kind=='tomato' else v.endswith('/floor'))
            # Actors identify the food. The support can be static, in
            # which case only the native collider carries the socket name.
            J=0.
            for s in self.rows:
                for a,b,ca,cb,pt,normal,j,d in s['contacts']:
                    if a.endswith('/'+name) and (aligned(b) or aligned(cb)):J+=j[2]
                    if b.endswith('/'+name) and (aligned(a) or aligned(ca)):J-=j[2]
            item['support_N']=J/.05
        return dict(values=L.values(),items=items,support_N=L.slot_normal,
                    pose={k:[*L.p[k],*L.q[k]] for k in self.code.KEYS},temperature_C=L.temperatures,
                    sleeping_socket_pairs=L.sleeping_pairs,crease_work_J=L.gusset_work)

    def surface(self):
        self.ready()
        L=self.state
        temp=L.temperatures
        out={self.code.path(k):273.15+float(temp[k]) for k in self.code.KEYS}
        out.update({p:273.15+temp[key] for p,key in L.appliance_surfaces.items()})
        for k in ('left_gusset','right_gusset','bread_bin','bag_slot'):
            out[self.code.path(k)]=273.15+temp[k]
        for i in range(6):out[self.code.path('socket'+str(i))]=273.15+temp['shelf']
        return out

    def publish(self):self.state.surface()
    def listen(self):return self.sound.emit(self.rows)
    def release(self):
        self.meter.subscription=None
        self.state.gussets.close()
        self.state.view=None
        self.state.tensor_api=None
