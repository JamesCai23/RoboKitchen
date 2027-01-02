"""04C4 cream110. Private physical station. The mobile robot alone issues actuator targets."""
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
    import subprocess, os
    scratch=Path(host.root)/'native_runtime'
    scratch.mkdir(exist_ok=True)
    for f in task.glob('*.py'):shutil.copyfile(f,scratch/f.name)
    shutil.copyfile(payload/'amounts.json',scratch.parent/'amounts.json')
    for source,dest in [('strand.cpp','rods73.so'),('contact.cpp','contact73.so'),('geometry.cpp','geometry73.so')]:
        subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O3','-ffp-contract=off','-fno-math-errno','-fopenmp',str(task/source),'-o',str(scratch/dest)],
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
        ns='_en26_04C4_644'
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
    steps_per_tick=6

    def __init__(self,host):
        self.host=host
        if host.task!='04C4':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('recipe')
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
        self.names=['Knob1','Knob4']
        self.paths=['/World/'+n for n in self.names]
        # Retain the native translational guide, mass and support. The
        # carved scoop and handle colliders receive real bilateral contacts.
        from pxr import Gf, PhysxSchema as X
        h=self.host;s=h.stage
        path='/World/Spatola'
        self.paths.append(path)
        wood=UsdGeom.Mesh.Get(s,'/World/Cuoco/Live_wood')
        self.wood=wood
        self.origin=self.code.PARK.copy()
        self.xyz=np.array(wood.GetPointsAttr().Get())
        delta=self.xyz-self.origin
        self.moving=np.flatnonzero((delta[:,0]>-.19)&(delta[:,0]<.05)&(abs(delta[:,1])<.037)&(delta[:,2]>-.02)&(delta[:,2]<.24))
        print('WOOD',len(self.moving),len(self.xyz),flush=True)
        if len(self.moving)!=1000:raise ValueError('paddle vertices not separable')
        rigid=UsdGeom.Xform.Define(s,path)
        rigid.AddTranslateOp().Set(Gf.Vec3d(*map(float,self.origin)))
        obj=rigid.GetPrim()
        P.RigidBodyAPI.Apply(obj)
        mass=P.MassAPI.Apply(obj);mass.CreateMassAttr(.088)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.))
        rb=X.PhysxRigidBodyAPI.Apply(obj)
        rb.CreateLockedRotAxisAttr(7);rb.CreateSleepThresholdAttr(0.)
        rb.CreateLinearDampingAttr(0.)
        X.PhysxContactReportAPI.Apply(obj).CreateThresholdAttr(0.)
        def solid(shape):
            prim=shape.GetPrim()
            P.CollisionAPI.Apply(prim)
            c=X.PhysxCollisionAPI.Apply(prim)
            c.CreateContactOffsetAttr(.0005);c.CreateRestOffsetAttr(0.)
        for name,subset in [('Bowl',self.moving[:880]),('Handle',self.moving[880:])]:
            pts=self.xyz[subset]-self.origin
            mesh=UsdGeom.Mesh.Define(s,path+'/'+name)
            mesh.CreateVisibilityAttr('invisible')
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts,'f')))
            from scipy.spatial import ConvexHull
            hull=ConvexHull(pts)
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(hull.simplices.ravel(),'i')))
            mesh.CreateFaceVertexCountsAttr([3]*len(hull.simplices))
            solid(mesh);P.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        if not s.GetPrimAtPath('/World/Rest'):
            rest=UsdGeom.Cylinder.Define(s,'/World/Rest')
            rest.CreateRadiusAttr(.029);rest.CreateHeightAttr(.004)
            rest.AddTranslateOp().Set(Gf.Vec3d(*map(float,self.origin-[0.,0.,.009])))
            rest.CreateDisplayColorAttr([(.045,.042,.035)])
            solid(rest)
        # Same counter-supported pan stop and supported radius as the
        # native experiment. Its physical support is the visible pan bottom.
        if not s.GetPrimAtPath('/World/RangeBase'):
            stove=UsdGeom.Cylinder.Define(s,'/World/RangeBase')
            stove.CreateRadiusAttr(.119);stove.CreateHeightAttr(.004)
            stove.AddTranslateOp().Set(Gf.Vec3d(*map(float,self.code.PAN-[0.,0.,.002])))
            stove.CreateVisibilityAttr('invisible');solid(stove)
        self.actor=PS.sdfPathToInt(path)
        self.drag=np.zeros(3)
        self.mic=self.load('sound').Sound()
        self.garlic=self.mush=self.simmer=0.
        self.wine=False

    def attach(self):
        self.zero={n:self.host.read(n)[1].copy() for n in self.names}
        self.state=self.code.Task(full=True)
        import omni.physics.tensors as tensors
        self.sv=tensors.create_simulation_view('numpy',self.host.sid)
        self.body=self.sv.create_rigid_body_view('/World/Spatola')
        if self.body.count!=1:raise RuntimeError('missing physical scoop')
        self.state.defer_drive=True

    def read_dials(self):
        from scipy.spatial.transform import Rotation
        return {n:float(np.linalg.norm(Rotation.from_matrix(
                    self.host.read(n)[1]@r.T).as_rotvec())) for n,r in self.zero.items()}

    def passive(self,i,dt):
        if self.drag.any():
            import carb
            self.host.sim.apply_force_at_pos(self.host.sid,self.actor,carb.Float3(*map(float,self.drag)),
                carb.Float3(*map(float,self.state.driver.p)),'Force')
    def publish(self):
        from pxr import Gf
        offsets=self.state.driver.p-self.origin
        q=self.xyz.copy();q[self.moving]=self.xyz[self.moving]+offsets
        self.wood.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(q))
        self.wood.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([q.min(0),q.max(0)],'f')))
    def release(self):self.mic=None

    def observe(self,i,dt):
        s=self.state
        d=self.read_dials()
        pose=self.body.get_transforms()[0].copy()
        s.driver.p=pose[:3].astype(float)
        s.driver.v=self.body.get_velocities()[0,:3].astype(float)
        d['paddle_m']=s.driver.p;d['paddle_m_s']=s.driver.v
        if abs(pose[6])<.99999:raise RuntimeError('unlocked scoop axis')
        if i==5:
            pan,pot=[min(1.,d[n]/math.radians(147.)) for n in self.names]
            s.power,s.setpoint=1130.*pan,21.+130.*pan
            s.heating=1980.*pot
            # Unassisted resting nests and heat. No manipulation command.
            s.impulse=s.impact=s.flow=s.pulse=s.shear=s.contact=0.
            s.force={}
            # Use the incoming measured pose and velocity in the original
            # shear and rod laws. Drop the script target and return only
            # material reaction to the next PhysX interval.
            s.paddle(s.driver.p)
            _,self.drag=s.pending_drive;s.pending_drive=None
            s.rods.step(s)
            s.drops()
            s.thermal(.05)
            s.sec+=.05
            s.t+=.05
            s.tick+=1
            if s.pan['dry_white_wine']>0:self.wine=True
            if not self.wine and s.metal>91:
                self.garlic+=.05*float(s.pan['garlic_clove']>0)
                self.mush+=.05*float(s.mush)
            self.simmer+=.05*float(s.pan['double_cream']>180 and s.sauce>=93.)
        return d

    def project(self):
        s=self.state
        r=s.record()
        q=r['fork_contact']
        good=s.filled&(s.bowl>0)&(q['normal_N']>0)
        side=np.linalg.norm(s.leaf-self.code.SIDE)<.012
        loss=s.vapor['dry_white_wine']/s.issued['dry_white_wine']
        if s.reduction is not None:loss=1.-s.reduction/s.issued['dry_white_wine']
        v=dict(cooked_pasta_g=s.absorb,sauteed_mushroom_g=r['brown']*r['mushroom_g'],
            soft_onion_g=s.pan['onion']*s.onion,mushroom_fry_s=self.mush,garlic_fry_s=self.garlic,
            wine_reduced_fraction=loss,pasta_boil_s=s.cooktime,reserved_water_ml=s.drawn,
            cream_simmer_s=self.simmer,water_returned_g=s.pan['reserve'],toss_J=s.toss,
            min_sauced_pasta_g=min(s.bowl),salad_on_side_g=s.issued['mixed_leaf_salad']*side,
            parsley_in_pasta_g=(s.issued['parsley']-s.stock['parsley'])*bool(s.inpan),filled_bowls=int(good.sum()))
        units={'butter':14.1,'onion':126.,'double cream':.99,'olive oil':13.65,'dry white wine':.99,
                'lemon':113.,'garlic clove':5.}
        lots={}
        for title,(u,amount) in ISSUE.items():
            key=title.replace(' ','_')
            initial=s.issued[key]
            scale=units.get(title,1.)
            if key in s.stock:rem=s.stock[key]
            elif key=='mixed_leaf_salad':rem=initial*(not side)
            elif key=='tagliatelle':rem=initial*(s.cooktime==0 and s.absorb==0)
            elif key=='pasta_water':rem=initial*(s.waterloss==0 and s.absorb==0 and s.drawn==0)
            elif key=='chestnut_mushroom':rem=s.m0.sum()*(not self.mush)
            else:raise ValueError(key)
            rem=min(initial,rem)
            lots[title]=dict(unit=u,issued=initial/scale,used=(initial-rem)/scale,remaining=rem/scale)
        self.assist+=np.linalg.norm(q['tine_force_N'],axis=1).sum()+np.linalg.norm(q['paddle_force_N'])
        return dict(values=v,lots=lots,served_ids=['bowl'+str(j) for j in np.flatnonzero(good)],
            min_support_N=min(q['normal_N']),max_speed_m_s=max(max(r['speed']),max(q['peak_speed']),np.linalg.norm(s.lv)),
            control=dict(paddle_m=s.driver.p,paddle_m_s=s.driver.v,shear=s.shear,drag_N=self.drag),native=r,heater_J=s.energy,substeps=self.rows,finger_m=[self.host.read('robot_fl_link'+j)[0] for j in ('7','8')])

    def surface(self):
        self.ready()
        s=self.state
        return {'/World/Cuoco/Live_iron':273.15+s.metal,'/World/Cuoco/Live_water':273.15+s.water,
                '/World/Cuoco/Live_chestnut':273.15+s.ts.mean()}
    def listen(self):return self.mic.audio(self.state).copy(order='C')


ISSUE = {'butter': ('tbsp', 1.0), 'onion': ('count', 1.0), 'chestnut mushroom': ('g', 250.0), 'double cream': ('ml', 200.0), 'tagliatelle': ('g', 300.0), 'pasta water': ('ml', 2000.0), 'mixed leaf salad': ('g', 100.0), 'olive oil': ('tbsp', 2.0), 'dry white wine': ('ml', 100.0), 'lemon': ('count', 1.0), 'parmesan': ('g', 200.0), 'parsley': ('g', 10.0), 'salt': ('g', 2.0), 'black pepper': ('g', 0.5), 'garlic clove': ('count', 1.0)}
