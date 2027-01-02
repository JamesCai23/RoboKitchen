"""10C2 scones108. Private physical station. The mobile robot alone issues actuator targets."""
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
                if not (a.startswith('/World/robot_') or b.startswith('/World/robot_') or '/World/SconeTray' in (a,b)):continue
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
    import subprocess, os
    scratch=Path(host.root)/'native_runtime'
    scratch.mkdir(exist_ok=True)
    for f in task.glob('*.py'):shutil.copyfile(f,scratch/f.name)
    shutil.copyfile(payload/'amounts.json',scratch.parent/'amounts.json')
    for source,dest in [('surface.cpp','../surface.so')]:
        subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O3',str(task/source),'-o',str(scratch/dest)],
                       check=True,cwd=scratch,env=dict(os.environ,TMPDIR=str(scratch)))
    task=scratch
    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_10C2_644'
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
        if host.task!='10C2':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('batch')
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
        self.names=['Bake','Roaster','ReheatDoor']
        self.paths=['/World/'+k for k in self.names]
        import json
        reference=Path(self.host.payload).parents[2]/'references/runtime/scenes/kitchen_10/interaction.json'
        for j in json.loads(reference.read_text())['joints']:
            if j['joint'].split('/')[2] in self.names[1:]:
                d=P.DriveAPI.Apply(self.host.stage.GetPrimAtPath(j['joint']),'angular')
                d.CreateTargetPositionAttr(0.)
                d.CreateTargetVelocityAttr(0.)
                d.CreateStiffnessAttr(24.)
                d.CreateDampingAttr(2.55)
                d.CreateMaxForceAttr(j['force'])
        # Mobile tray, same dimensions, mass and level orientation as geometry.box.
        from pxr import PhysxSchema as X
        stage=self.host.stage
        self.batch656=self.code.Batch('normal',False)
        tray=self.batch656.tray
        self.origin=tray.p*.001
        self.mesh=UsdGeom.Mesh.Get(stage,'/World/Reset_10C2/Group001_tray')
        self.orig=np.array(self.mesh.GetPointsAttr().Get(),dtype=float)
        if not np.allclose(np.ptp(self.orig,axis=0),[358.,206.,13.],atol=2e-6):raise ValueError(('tray dimensions',self.orig.min(0),self.orig.max(0)))
        world=self.mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        if not np.allclose(world.Transform(tuple(self.batch656.tray.p)),self.origin,atol=1e-6):raise ValueError('tray units')
        self.trayPath='/World/SconeTray'
        self.paths.append(self.trayPath)
        holder=UsdGeom.Xform.Define(stage,self.trayPath)
        holder.AddTranslateOp().Set(tuple(self.origin))
        holder.CreateVisibilityAttr('invisible')
        prim=holder.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        P.MassAPI.Apply(prim).CreateMassAttr(tray.tare*.001)
        X.PhysxRigidBodyAPI.Apply(prim).CreateLockedRotAxisAttr(7)
        X.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)
        X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        def box(key,pos,dim):
            g=UsdGeom.Cube.Define(stage,self.trayPath+'/'+key)
            g.CreateSizeAttr(1.)
            g.AddTranslateOp().Set(tuple(np.array(pos)*.001))
            g.AddScaleOp().Set(tuple(np.array(dim)*.001))
            P.CollisionAPI.Apply(g.GetPrim())
            X.PhysxCollisionAPI.Apply(g.GetPrim()).CreateContactOffsetAttr(.00035)
        box('bed',(0,0,2.5),(358,206,5))
        for i,k in enumerate((-1,1)):
            box('rimX'+str(i),(k*175.5,0,9),(3.5,186,8))
            box('rimY'+str(i),(0,k*99.5,9),(338,3.5,8))
        self.mic=self.load('sensors').Audio()
        self.work=[]
        self.warm=[]
        self.bake=[]
        self.fills=[]

    def attach(self):
        self.zero={n:self.host.read(n)[1].copy() for n in self.names}
        import omni.physics.tensors as tensor
        self.state=self.batch656
        self.view=tensor.create_simulation_view('numpy',self.host.sid)
        self.carrier=self.view.create_rigid_body_view(self.trayPath)
        if self.carrier.count!=1:raise RuntimeError('missing tray')
        self.tray_loads=[]
        self.last=self.state.ovenT

    def dial(self,name):
        r=self.host.read(name)[1]@self.zero[name].T
        return math.atan2(r[1,0],r[0,0])

    def passive(self,i,dt):pass

    def observe(self,i,dt):
        s=self.state
        tray=s.tray
        tray.p[:]=self.carrier.get_transforms()[0,:3]*1000.
        tray.v[:]=self.carrier.get_velocities()[0,:3]*1000.
        support={}
        for a,b,_,_,j,_ in self.hand[-1]['contacts']:
            if not (a.startswith(self.trayPath+'/') or b.startswith(self.trayPath+'/')):continue
            source=b if a.startswith(self.trayPath+'/') else a
            if not source.startswith('/World/robot_') and abs(j[2])>0:
                support[source]=support.get(source,0.)+abs(j[2])/dt
        self.tray_loads.append(support)
        rot=self.host.read('Roaster')[1]@self.zero['Roaster'].T
        angles=dict(Roaster=math.degrees(math.atan2(rot[2,1],rot[1,1])),
                    ReheatDoor=math.degrees(self.dial('ReheatDoor')),Bake=math.degrees(self.dial('Bake')))
        if i==11:
            s.angles.update(angles)
            tray.support=None
            list(s.run_ticks(1))
            tray.reaction=sum(sum(z.values())for z in self.tray_loads)/len(self.tray_loads)
            if support:tray.support=max(support,key=support.get)
            self.tray_loads=[]
            if s.tick!=self.tick+1:raise RuntimeError('material clock')
            if 30<s.jug.t<48 and s.milk_time>0:self.warm.append(s.jug.lot[self.code.unit('milk')])
            if np.linalg.norm(s.tray.p-self.code.oven)<40 and s.pieces and all(p.support=='tray' for p in s.pieces):
                if self.last+(s.ovenT-self.last)*29/.05>120.5:self.bake.append(s.tick)
            self.last=s.ovenT
        angles.update(tray_m=tray.p*.001,tray_v=tray.v*.001,support_N=support)
        return angles

    def project(self):
        s=self.state
        c=self.code
        if abs(s.balance())>1.e-6:raise RuntimeError('uncalibrated inventory')
        if s.pieces or s.faces or s.actor is not None:raise RuntimeError('requires instrumented dough work')
        ledger={}
        for j,k in enumerate(c.names):
            lot=c.lots[k]
            used=lot['issued']*(1.-s.b[k].lot[j]/lot['total_g'])
            ledger[k.replace('_',' ')]=dict(unit=lot['unit'],issued=lot['issued'],used=used,remaining=lot['issued']-used)
        def least(seq):return min(seq) if seq else sum(seq)
        p=s.pieces
        v=dict(cut_scones=len(p),baked_scones=sum(max(q.temp)>86 for q in p),
             dry_mix_J=sum(j for dry,j in self.work if dry),rubbed_crumb_g=c.issue[c.unit('butter')]*s.chips[:,2].mean(),
             microwave_s=s.milk_time,warm_milk_g=sum(self.warm[-1:]),lemon_in_milk_g=s.acid,
             knife_mix_J=sum(j for dry,j in self.work if not dry),fold_count=s.fold,dough_depth_cm=s.height/10.,
             first_cut=len(s.cuts[:4]),recut=len(s.cuts[4:]),min_egg_glaze_g=least([a.glaze for a in p]),
             bake_s=len(self.bake)/20.,min_rise_mm=least([a.rise for a in p]),
             min_golden_area_mm2=least([a.area for a in p]),cooling_K=least([a.cool for a in p]),
             split_scones=sum(a.fracture>=1 for a in p),min_jam_g=least([f[0] for f in self.fills]),
             min_clotted_cream_g=least([f[1] for f in self.fills]),filled_scones=len(self.fills))
        return dict(values=v,lots=ledger,served_ids=[f[2] for f in self.fills],min_support_N=least([a.reaction for a in p]),
                    max_speed_m_s=max(np.linalg.norm(q.v) for q in s.b.values())*.001,
                    tray_m=s.tray.p*.001,tray_shift_m=np.linalg.norm(s.tray.p*.001-self.origin),tray_C=s.tray.t,
                    tray_N=s.tray.reaction,oven_C=s.ovenT,native=s.sense(),substeps=self.rows,finger_m=[self.host.read('robot_fl_link'+j)[0] for j in ('7','8')])

    def surface(self):
        self.ready()
        s=self.state
        return {'/World/Reset_10C2/Group001_tray':273.15+s.tray.t,
                '/World/Reset_10C2/Group032_butter':273.15+s.b[self.code.B].t}
    def publish(self):
        points=np.asarray(self.orig+self.state.tray.p-1000.*self.origin,dtype='f')
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        self.mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([points.min(0),points.max(0)])))
    def release(self):self.mic=None
    def listen(self):
        ear=self.ears[-1]
        right=ear[1]-ear[0]
        return self.mic.tick(self.state,np.r_[1000.*ear.mean(0),right/np.linalg.norm(right)])
