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

TASK='02P'
REVISION='flow102'
class Adapter(Base):
    steps_per_tick=2
    probe='/World/Lid1'
    spatial_paths=('/World/Prep/Jet',)
    def install(self):
        import ast
        for name in ('spec','fluid'):
            obj=self.native(name)
            if sys.modules.setdefault(name,obj) is not obj:raise RuntimeError('ambiguous '+name)
        self.spec=self.native('spec')
        self.native('scene').prepare(self.host.stage)
        self.dynamic(self.spec.PATH.values())
        self.draw=self.native('fluid').WaterMeshes(self.host.stage)
        # Only instantiate the PCM generator. No camera, policy or launcher imports.
        fn=self.source/'task/sensors.py'
        node=next(n for n in ast.parse(fn.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='Sound')
        ns=dict(vars(self.spec),math=math,np=np)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(fn),'exec'),ns)
        self.sound=ns['Sound']()
        if self.spec.SUB!=2 or self.spec.H!=.025:raise RuntimeError('unexpected cadence')
    def start(self):
        h=self.host
        self.state=self.native('rig').Plant(h.stage,h.sid,h.sim,h.eng)
        self.meter=self.state.contact
        self.observe()
    def observe(self):
        s=self.state
        self.snapshot(s.observed(),command=self.loads() or None,pose=s.snapshot(),mass_kg=s.weighed(),
                      body_C=s.F.temp, liquid_C=s.F.water)
    def durations(self):
        for _ in range(self.steps_per_tick):
            self.rows.append(self.state.step(None))
            self.host.t+=self.spec.H
        return ()
    def commit(self):
        self.pcm=np.frombuffer(self.sound.tick(self.rows,self.state),dtype='<i2').reshape(2400,2)
        self.observe()
    def paint(self):
        self.draw.draw(self.state.F,self.state.A)
    def surface(self):
        f=self.state.F
        out={self.spec.PATH[k]:v+273.15 for k,v in f.temp.items()}
        out.update({self.spec.PATH[k]+'/Water':v+273.15 for k,v in f.water.items()})
        if f.drops:out[self.spatial_paths[0]]=273.15+float(f.drops[0][3])
        return out
    def surface_at(self,path,xyz):
        if path not in self.spatial_paths:raise KeyError(path)
        drops=self.state.F.drops
        if not drops:return np.zeros(len(xyz))
        centers=np.array([d[0] for d in drops])
        temp=np.array([d[3] for d in drops])+273.15
        from scipy.spatial import cKDTree
        return temp[cKDTree(centers).query(xyz)[1]]
