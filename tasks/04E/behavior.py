"""04E peppers103. Private physical station. The mobile robot alone issues actuator targets."""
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

def eigen_include666():
    import os
    include=Path(os.environ.get("EIGEN3_INCLUDE_DIR","/usr/include/eigen3"))
    if not all((include/"Eigen"/f).is_file() for f in ("Core","Dense","Geometry","src/Core/util/Macros.h")):
        raise FileNotFoundError("missing Eigen 3.4 headers: "+str(include))
    return str(include)

def compile666(task):
    import subprocess
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-ffp-contract=off','-DEIGEN_DONT_PARALLELIZE',
        '-DEIGEN_NO_DEBUG','-I'+eigen_include666(),'-shared',str(task/'mechanics.cpp'),'-l:liblapack.so.3',
        '-o',str(task/'mechanics.so')],check=True)

def native(host):
    payload=Path(host.payload)

    task=payload/'task'
    # Native accelerators write beside their source. Build only inside this trial.
    private=Path(host.root)/'solver'/'payload'/'task'
    private.mkdir(parents=True,exist_ok=False)
    for f in task.iterdir():
        if f.suffix in ('.py','.cpp','.json'):shutil.copyfile(f,private/f.name)
    task=private
    compile666(task)
    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_04E_644'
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
    steps_per_tick=12

    def __init__(self,host):
        self.host=host
        if host.task!='04E':raise RuntimeError('wrong station')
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
        import ast
        c=self.code
        s=self.host.stage
        rest=self.load('rest')
        def mesh_points(path):
            names=[q for q in Usd.PrimRange(s.GetPrimAtPath(path)) if q.IsA(UsdGeom.Mesh)
                   and UsdGeom.Imageable(q).ComputeVisibility()!='invisible']
            return UsdGeom.Mesh(names[-1]).GetPointsAttr().Get()
        wood=rest.BoardContact(mesh_points(c.ROOT+'/Bodies/knife/JapaneseKnife'),mesh_points(c.ROOT+'/Board'))
        ids=[]
        offsets=[]
        curves=[]
        widths=[]
        skin={}
        for ix,name in enumerate(c.COLORS):
            for j in range(8):
                o,vis,hulls,m,bend,width=c.shell(ix,j)
                skin[9*ix+j]=vis[0][1]
                ids.append(name+str(j))
                offsets.append(o)
                curves.append(bend)
                widths.append(width)
            ids.append(name+'Core')
            offsets.append(c.CORE_ORIGIN.copy())
        for ix,name in enumerate(c.COLORS):
            ids.append(name+'Seed')
            offsets.append(c.core(ix)[-1][1].mean(0))
        ids.append('knife')
        offsets.append(np.zeros(3))
        self.paths=[c.ROOT+'/Bodies/'+name for name in ids]
        bodies=[P.MassAPI(s.GetPrimAtPath(p)) for p in self.paths]
        self.layout=dict(wood=wood,ids=ids,offsets=np.array(offsets),
                         masses=np.array([b.GetMassAttr().Get() for b in bodies]),
                         inertias=np.array([b.GetDiagonalInertiaAttr().Get() for b in bodies],dtype=float),
                         curvature=curves,thickness=widths,service_skin=skin)
        # Reuse only the original native impact and cutting-work modes.
        src=Path(c.__file__).with_name('evidence.py')
        tree=ast.parse(src.read_text())
        tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Sound']
        ns={'np':np}
        exec(compile(tree,str(src),'exec'),ns)
        self.sound=ns['Sound']()

    def attach(self):
        h=self.host
        m=self.state=self.code.Mechanism(h.sim,h.sid,self.layout,'robot')
        m.enabled[:]=False

    def passive(self,i,dt):
        m=self.state
        if i==0:
            m.tick_peak=0.
            m.audio_events.clear()
            m.drive_log.clear()
            m.tick_gap.fill(0.)
            m.support_impulse.fill(0.)
            m.wood_impulse.fill(0.)
        if np.any(m.enabled):raise RuntimeError('external clamp enabled')
        q=m.rot
        F,Tau=m.worker.grip_forces()
        if F.any() or Tau.any():raise RuntimeError('active drive without fixture')
        m.external=F.copy()
        # Test every intact wall with the actual blade and body poses. Never
        # select a seam from a scripted path or a policy label.
        points=[]
        for seam in np.flatnonzero(m.active & (m.kind=='wall')):
            m.pending=int(seam)
            self.code.cut(m,F,Tau)
            points.extend(m.contact)
        m.pending=None
        m.contact=points
        m.worker.bridges()
        wood=m.wood.solve(m.pos[-1],q[-1],m.vel[-1],m.omega[-1],F[-1],Tau[-1])
        F[-1]+=wood[:3]/dt
        Tau[-1]+=wood[3:]/dt
        m.wood_impulse+=wood
        if m.wood.row['onset_J']:
            m.audio_events.append((m.t+dt,'impact',m.wood.row['onset_J'],m.pos[-1,0]))
        # Convection and conduction to the contacted support use actual surface proximity.
        m.temp+=(self.code.ROOM_K-m.temp)*dt/m.air_time
        self.prev=m.vel.copy()

        self.forces=F.copy()
        self.wood=wood.copy()
        m.view.apply_forces_and_torques_at_position(np.ascontiguousarray(F[m.native_order],dtype='f'),
            np.ascontiguousarray(Tau[m.native_order],dtype='f'),None,m.all_idx,True)

    def observe(self,i,dt):
        H=dt
        m=self.state
        F=self.forces
        prev=self.prev
        wood=self.wood
        ROOM_K=self.code.ROOM_K
        m.t+=H
        m.read()
        # Momentum residual is the measured PhysX resultant from collision constraints.
        residual=m.mass[:,None]*(m.vel-prev)-H*(F+m.mass[:,None]*[0,0,-9.81])
        # Residual excludes the explicitly applied contact. Count it once.
        m.support_impulse+=residual[:,2]
        m.support_impulse[-1]+=wood[2]
        normal=np.maximum(0,residual[:,2])
        impact=np.maximum(0,-prev[:,2])*normal
        fresh=(impact>2e-7)&(prev[:,2]<-.025)&~m.bearing
        m.bearing=normal>m.mass*9.81*H*.02
        for j in np.flatnonzero(fresh):
            m.audio_events.append((m.t,'impact',float(impact[j]),m.pos[j,0]))
        normal[-1]+=wood[2]
        m.wood.row['after_gap_m']=m.wood.gap(m.pos[-1],m.rot[-1])
        m.wood.row['native_residual_Ns']=residual[-1]
        supported=(normal>m.mass*9.81*H*.25)
        m.temp+=supported*(ROOM_K-m.temp)*H/125.

        if i==11:m.tick+=1
        return m.contact

    def project(self):
        m=self.state
        obs=m.observation()
        if obs['tick']!=self.tick:raise RuntimeError('native tick mismatch')
        if self.contacts:
            obs['fixture_ids']=sorted({p.split('/')[4] for r in self.contacts for p in r['pair']
                                       if p.startswith(self.code.ROOT+'/Bodies/')})
        obs['knife_contacts']=[v for group in self.rows for v in group]
        return dict(values=obs,zones=obs['zones'],fixture_ids=obs['fixture_ids'])

    def surface(self):
        self.ready()
        return {p:float(t) for p,t in zip(self.paths,self.state.temp)}

    def publish(self):
        # All cut surfaces are rigid children of the original tissue bodies.
        return None

    def listen(self):return self.sound.block(self.state.t-.05,self.state.audio_events)
    def release(self):self.state.view=self.state.tv=None
