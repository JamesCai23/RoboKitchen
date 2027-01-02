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

TASK='05M'
REVISION='rinse118'

class Adapter(Base):
    steps_per_tick=2
    probe='/World/b2'
    def install(self):
        import sysconfig, subprocess, shutil
        # Compile the selected code outside the immutable payload.
        d=self.host.out/'kernels'
        d.mkdir()
        (d/'task').mkdir()
        shutil.copy2(self.source/'build.py',d)
        shutil.copy2(self.source/'task/kernels.cpp',d/'task')
        subprocess.run([sys.executable,'-B',str(d/'build.py')],env=dict(os.environ,TMPDIR=str(d)),check=True)
        sys.modules[self.module].__path__.append(str(d/'task'))
        self.code=self.native('plant')
        self.dynamic(self.code.PATHS.values())
        if self.code.H!=.025:raise RuntimeError('wrong solver')
    def start(self):
        h=self.host
        self.meter=self.native('contacts').Contacts(h.sim,h.eng)
        self.state=self.code.Plant(h.stage,h.sid,h.sim,h.eng,self.meter)
        self.sound=self.native('sound')
        self.acoustics=self.sound.Sound()
        self.snapshot(self.state.reading(),items=self.items())
    def items(self):
        result={}
        for k in self.code.BODIES:
            paths=sorted(self.state.support[k])
            rods=[int(p[15:]) for p in paths if p.startswith('/World/washer/p') and p[15:].isdigit()]
            kind={'g':'glass','b':'bowl','p':'plate'}[k[0]]
            zone='-'
            if kind=='glass' and any(p.startswith('/World/Mat/') for p in paths):zone='mat'
            if kind=='bowl' and any(750<=x<=797 for x in rods):zone='upper'
            if kind=='plate' and (any(702<=x<=749 for x in rods) or any(p.startswith('/World/LowerTines/') for p in paths)):zone='lower'
            result[k]=dict(kind=kind,zone=zone,origin=k,support_N=None,contacts=paths)
        return result
    def pre(self,dt):
        self.state.pre(dict(drives={},grips=[]))
    def post(self,dt):
        return self.state.post()
    def commit(self):
        self.sound.MICS=self.ears()
        self.pcm=np.frombuffer(self.acoustics.tick(self.rows),dtype='<i2').reshape(2400,2)
        hand=self.loads()
        cmd=dict(drives={k:hand.get(k) for k in self.code.HINGES},spin='sprayArm' in hand,
                 grips=[k for k in hand if k not in self.code.HINGES and k!='sprayArm'])
        self.snapshot(self.state.reading(),items=self.items(),support_N=None,command=cmd,
                      T_C=self.state.fields(),impulses_Ns=[r['J'] for r in self.rows])
    def paint(self):self.state.wet.update(self.state)
    def surface(self):
        self.ready()
        out={'/World':self.code.ROOM+273.15}
        out.update({'/World/'+k:273.15+float(v) for k,v in self.state.fields().items()})
        return out
