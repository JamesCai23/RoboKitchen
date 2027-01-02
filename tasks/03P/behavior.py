"""A single station, loaded via the selected solver package in an isolated namespace."""
from pathlib import Path
import importlib, importlib.util, json, math, os, sys
import numpy as np
from pxr import UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools as T

def plain(obj):
    if isinstance(obj,dict):return {str(k):plain(v) for k,v in obj.items()}
    if isinstance(obj,set):return sorted(plain(v) for v in obj)
    if isinstance(obj,(tuple,list,np.ndarray)):return [plain(v) for v in obj]
    if isinstance(obj,np.generic):obj=obj.item()
    if isinstance(obj,float) and not math.isfinite(obj):raise ValueError('nonfinite sensor value')
    return obj

class Base:
    spatial_paths=()
    substeps=1
    def __init__(self,h):
        self.host=h
        if (h.task,h.station["revision"])!=(TASK,REVISION):
            raise ValueError("Incorrect physical model")
        self.source=h.payload
        self.root=h.root.parent
        directory=self.source/'task'
        self.module='_behavior_'+h.task
        if self.module not in sys.modules:
            if (directory/'__init__.py').is_file():
                spec=importlib.util.spec_from_file_location(self.module,directory/'__init__.py',submodule_search_locations=[str(directory)])
                package=importlib.util.module_from_spec(spec)
                sys.modules[self.module]=package
                spec.loader.exec_module(package)
            else:
                import types
                package=types.ModuleType(self.module)
                package.__path__=[str(directory)]
                sys.modules[self.module]=package
        if Path(sys.modules[self.module].__path__[0])!=directory:raise RuntimeError('mixed task modules')
        self.tick=0
        self.display=-1
        self.rows=[]
        self.pending=False
        self.packet=self.pcm=self.meter=None
    def native(self,name):
        return importlib.import_module(self.module+'.'+name)
    def dynamic(self,paths):
        self.tracked=set()
        for path in paths:
            body=P.RigidBodyAPI.Get(self.host.stage,path)
            if not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
                raise RuntimeError('missing movable body '+path)
            self.tracked.add(path.rsplit('/',1)[1])
    def probe_pose(self):
        tr=self.host.eng.get_rigidbody_transformation(self.probe)
        if not tr['ret_val']:raise RuntimeError(self.probe)
        return [float(tr['position'][i]) for i in range(3)]+[float(tr['rotation'][i]) for i in range(4)]
    def ears(self):
        pos,rot=self.host.base_pose()
        return pos+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@rot.T
    def loads(self):
        out={}
        for pair,(impulse,point) in self.host.hits.items():
            if impulse<=0 or not any(k.startswith('robot_') for k in pair):continue
            for k in pair:
                if k in self.tracked:out[k]=out.get(k,0.)+20*float(impulse)
        return out
    def snapshot(self,values,**extras):
        loads=self.loads()
        self.packet=plain(dict(tick=self.tick,values=values,robot_force_N=sum(loads.values()),robot_loads_N=loads,
                               ears_m=self.ears(),substeps=len(self.rows),**extras))
    def ready(self):
        if self.packet is None or self.pending or self.rows or self.tick!=self.host.tick:raise RuntimeError('incomplete interval')
    def measure(self):
        self.ready()
        return {'physical':self.packet}
    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('no sound interval')
        return self.pcm
    def durations(self):yield from (1/(20*self.steps_per_tick),)*self.steps_per_tick
    def before(self,dt):
        if self.pending or self.tick!=self.host.tick:raise RuntimeError('unexpected physics call')
        self.pre(dt)
        self.pending=True
    def after(self,dt):
        if not self.pending:raise RuntimeError('missing solve')
        self.rows.append(self.post(dt))
        self.pending=False
    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or len(self.rows)!=self.steps_per_tick:raise RuntimeError('wrong tick')
        self.tick=self.host.tick
        self.commit()
        self.rows.clear()
    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.paint()
            self.display=self.tick
    def close(self):
        if self.meter is not None:
            for key in ('subscription','joint_subscription','sub'):
                if hasattr(self.meter,key):setattr(self.meter,key,None)
        self.meter=None

TASK='03P'
REVISION='green106'
class Adapter(Base):
    probe='/Wash/Colander/basket'
    steps_per_tick=4
    def install(self):
        from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,PhysxSchema
        import subprocess, inspect, textwrap
        s=self.host.stage
        self.mech=m=self.native('mechanics')
        if m.STEPS!=4 or m.DT!=.0125:raise RuntimeError('unexpected cadence')
        self.paths={k:v for k,v in m.PATH.items() if k!='receiver'}
        self.dynamic(self.paths.values())
        for k in ('rotor','lid'):
            body=s.GetPrimAtPath(self.paths[k])
            b=X.PhysxRigidBodyAPI.Apply(body)
            b.CreateAngularDampingAttr(.065)
            b.CreateSolverPositionIterationCountAttr(16)
            b.CreateSolverVelocityIterationCountAttr(4)
            if hasattr(b,'CreateMaxAngularVelocityAttr'):b.CreateMaxAngularVelocityAttr(2300.)
            X.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
        sc=self.native('scene')
        # Geometry is already composed. Reuse just the native PhysX material setup.
        source=inspect.getsource(sc.setup)
        if source.count('  slip=UsdShade.Material.Define')!=1:raise RuntimeError('check native materials')
        source=source[source.index('  slip=UsdShade.Material.Define'):source.rindex(' return m')]
        ns=dict(vars(sc),s=s,physx=X)
        exec(compile(textwrap.dedent(source),sc.__file__,'exec'),ns)
        spring=P.DriveAPI.Apply(s.GetPrimAtPath('/World/Lever0/joint'),'angular')
        spring.CreateTypeAttr('force');spring.CreateTargetPositionAttr(0.)
        spring.CreateStiffnessAttr(.0014);spring.CreateDampingAttr(.00012);spring.CreateMaxForceAttr(.12)
        self.state=m.Greens('interactive',sc.supports(s))
        # Load native C++ leaf surface mesh kernel from our own private output.
        so=self.host.out/'leaf.so'
        subprocess.run(['c++','-std=c++17','-shared','-O2','-fPIC','-fopenmp',str(self.source/'task/leaf.cpp'),'-o',str(so)],check=True)
        render=self.native('leaf_render')
        loader=render.Leaves
        render.Leaves=lambda mesh,unused:loader(mesh,so)
        mats=sc.make_finish(s)
        try:self.draw=self.native('foliage').Lettuce(s,self.state,mats)
        finally:render.Leaves=loader
        self.water=self.native('water').Running(s,mats)
        self.temperature=self.native('camera').temperature
        self.thermal_paths=['/Wash/'+name for name in ('Colander','Crown0','Crown1','Cover','Receiver')]
        self.thermal_paths+=['/World/Well0_0','/World/Well0_1','/World/Faucet0']
        self.thermal_paths+=['/Wash/Leaves/'+L+str(i) for L in 'AB' for i in range(1,9)]
        self.thermal_paths+=[str(g.GetPath()) for g in s.GetPrimAtPath('/Wash/Fluid').GetChildren()]
        self.snd=self.native('sound')
        self.sound=self.snd.Sound()
        self.sound.queue=np.zeros((15000,2))
        self.fingers={}
        cache=UsdGeom.BBoxCache(0,['guide','default','proxy','render'])
        for side in ('fl','fr'):
            for j in ('7','8'):
                path='/World/robot_'+side+'_link'+j
                p=s.GetPrimAtPath(path)
                boxes=[cache.ComputeRelativeBound(g,p).ComputeAlignedRange() for g in Usd.PrimRange(p,Usd.TraverseInstanceProxies()) if g.HasAPI(P.CollisionAPI)]
                if not boxes:raise RuntimeError('missing jaw collision')
                self.fingers[side+j]=(path,np.array([a.GetMin() for a in boxes]),np.array([a.GetMax() for a in boxes]))
    def start(self):
        h=self.host
        ids={k:T.sdfPathToInt(v) for k,v in self.paths.items()}
        self.ids={v:k for k,v in ids.items()}
        self.meter=h.sim.subscribe_contact_report_events(self.receive)
        self.contacts=[]
        self.rig=self.mech.Wrenches(h.sim,h.eng,h.sid,ids,'interactive')
        self.hand={}
        self.assisted=False
        self.observe()
    def receive(self,headers,data):
        for h in headers:
            if h.actor0 not in self.ids and h.actor1 not in self.ids:continue
            names=[self.ids.get(a) or str(T.intToSdfPath(a)) for a in (h.actor0,h.actor1,h.collider0,h.collider1)]
            for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                d=data[j];v=[float(d.impulse[a]) for a in range(3)]
                if sum(map(abs,v))>=1.e-8:self.contacts.append([*names,*v,[d.position[a] for a in range(3)],d.separation])
    def jaw_forces(self):
        f=self.state
        # Native leaves have point-mass root DOFs. Require both solved jaws
        # in contact with the same petiole, retaining no grip after separation.
        f.jaw_grips={}
        f.button_force=0.
        center=self.mech.BOWL+[.137,0.,.014-.7*f.gate]
        points=np.vstack((f.root,center))
        finger={}
        button=[]
        for name,(path,low,high) in self.fingers.items():
            p,A=self.host.read(path.rsplit('/',1)[-1])
            q=(points-p)@A
            near=np.clip(q[:,None,:],low,high)
            d2=((near-q[:,None,:])**2).sum(axis=-1)
            ix=np.argmin(d2,axis=1)
            site=near[np.arange(len(q)),ix]@A.T+p
            d=np.sqrt(d2[np.arange(len(q)),ix])
            finger[name]=(site,d,path)
            if d[-1]<.007 and site[-1,2]>=center[2]:button.append((d[-1],path,site[-1]))
        if button:
            depth,path,x=min(button,key=lambda r:r[0])
            f.button_force=min(1.25,400*(.007-depth))
            self.react(path,[0.,0.,f.button_force],x)
        self.hand={}
        for side in ('fl','fr'):
            a,da,pa=finger[side+'7'];b,db,pb=finger[side+'8']
            ids=np.flatnonzero(np.maximum(da[:-1],db[:-1])<.003)
            for i in ids:
                if i in self.hand or np.dot(a[i]-points[i],b[i]-points[i])>0:continue
                goal=(a[i]+b[i])*.5
                f.jaw_grips[i]=(goal,f.angle[i],f.fold[i],'sort' if f.joined[i] else 'hold')
                self.hand[i]=((pa,a[i]),(pb,b[i]))
    def react(self,path,force,site):
        self.host.sim.apply_force_at_pos(self.host.sid,T.sdfPathToInt(path),tuple(force),tuple(site))
    def pre(self,dt):
        f=self.state;r=self.rig
        self.contacts.clear()
        self.jaw_forces()
        f.advance(self.host.t,r)
        r.events=[];r.drive=0.;r.pre_omega=r.omega;r.pre_load=f.lid_load
        if f.rootloads:r.apply('rotor',f.reaction,f.moment,'leaf load')
        for c in f.stops:r.apply(c['body'],-c['leaf_N'],c['moment_Nm'],'leaf boundary')
        for i,_,_,F,_ in f.grips:
            for path,x in self.hand[i]:self.react(path,-.5*F,x)
        self.assisted|=bool(f.grips or f.button_force)
    def post(self,dt):
        self.rig.read()
        self.state.update(self.host.t-dt,self.rig,self.contacts)
        self.snd.MIC=self.ears()
        return self.sound.substep(self.rig,self.state,self.contacts)
    def observe(self):
        f=self.state
        self.snapshot(f.values(self.rig),assisted=self.assisted or bool(self.loads()),boxes=f.box,supported=f.supported,
                      pose=self.rig.xyz,joined=f.joined,roots=f.root,in_basket=f.in_basket,grit_g=f.dirt,
                      water_ml=f.water,leaf_C=f.temperatures,leaf_grips=f.grips,gate_N=getattr(f,'push',None))
        self.assisted=False
    def commit(self):
        self.pcm=np.concatenate(self.rows)
        self.observe()
    def paint(self):
        self.draw.sync(self.state)
        self.water.sync(self.host.t,self.state,self.rig)
    def surface(self):
        return {path:self.temperature(path,self.state)+273.15 for path in self.thermal_paths}
