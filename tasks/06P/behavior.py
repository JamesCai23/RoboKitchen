"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='06P'

def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray,set)):return [plain(y) for y in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):raise ValueError('nonfinite '+TASK+' observation')
    return x

class Station:
    spatial_paths=()
    def __init__(self,h):
        self.host=h
        assert h.task==TASK
        self.folder=Path(h.payload).resolve()/'task'
        self.refs=self.folder.parents[3]/'references'
        self.pkg='_robot644_'+TASK
        ns=types.ModuleType(self.pkg)
        ns.__package__=self.pkg
        ns.__path__=[str(self.folder)]
        sys.modules[self.pkg]=ns
        self.tick=0
        self.pcm=self.packet=None
        self.display=-1
    def module(self,name):return importlib.import_module(self.pkg+'.'+name)
    def subset(self,name,classes,imports):
        path=self.folder/(name+'.py')
        body=ast.parse(path.read_text())
        body.body=[n for n in body.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in classes]
        if len(body.body)!=len(classes):raise RuntimeError('missing native definition '+name)
        obj=types.ModuleType(self.pkg+'.'+name)
        obj.__package__=self.pkg
        obj.__dict__.update(imports)
        exec(compile(body,str(path),'exec'),obj.__dict__)
        return obj
    def attach(self):self.host.sim.attach_stage(self.host.sid)
    def ears(self):
        p,u=self.host.base_pose()
        return p+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@u.T
    def measure(self):
        if self.host.tick!=self.tick or self.packet is None:raise RuntimeError('no synchronized measurement')
        return dict(physical=self.packet)
    def audio(self):
        if self.pcm is None:raise RuntimeError('missing native PCM')
        return self.pcm
    def close(self):pass
    def sync_display(self):pass
    def brief(self,m):return m['values']
    def contacts(self):
        return {'/'.join(k):20.*float(v[0]) for k,v in self.host.hits.items() if v[0]>0 and
                any(p.startswith('robot_') for p in k) and not all(p.startswith('robot_') for p in k) and 'robot_base' not in k}

class Adapter(Station):
    steps_per_tick=6
    def install(self):
        from scipy.signal import lfilter
        self.geom=self.module('geometry')
        if os.getenv('CPU_ROOT'):self.geom.semantics=lambda *args:None  # no RTX labels in a CPU probe
        self.sound=self.subset('sensors',{'Acoustics'},dict(np=np,lfilter=lfilter,math=math)).Acoustics()
        self.k=self.geom.Kitchen(self.host.stage,self.refs,self.host.out/'tissues')
        self.k.equipment()
        self.k.veg()
    def attach(self):
        # Dynamics owns the sole PhysX attach and the original one-microsecond parse.
        # The physical blade tests the same seam law against each still attached piece.
        # No commanded knife load or selected seam exists in the robot experiment.
        path=self.folder/'dynamics.py'
        code=path.read_text()
        old='if self.cutting and self.cutting not in self.broken:self.cut(self.cutting)'
        assert code.count(old)==1 and code.count("grip_N=self.loads['knife']['force_N']")==1
        code=code.replace(old,"for candidate in self.k.pieces:\n                if candidate not in self.broken:self.cut(candidate)")
        code=code.replace("grip_N=self.loads['knife']['force_N']","grip_N=None")
        ns=dict(__package__=self.pkg,__name__=self.pkg+'.dynamics')
        exec(compile(code,str(path),'exec'),ns)
        self.d=ns['Dynamics'](self.k)
        assert self.d.sid==self.host.sid and ns['SUBSTEPS']==self.steps_per_tick
    def start(self):
        self.snapshot()
    def snapshot(self):
        d=self.d
        if d.grips or d.extra or d.cutting:raise RuntimeError('external command')
        obs=d.observe()
        if not self.tick:
            parents={p["lot"] for p in self.k.pieces.values()}
            assert parents<=set(d.names)
            obs.update(heads=sum(k.startswith("head") for k in parents), cucumber_count=sum(k.startswith("cucumber") for k in parents))
        for contents in obs['groups'].values():
            for ids in contents.values():d.delivered.update(ids)
        obs.update(grips=self.contacts(),fractures=d.last_cut,actor_order=d.names,
                   pose=d.pose,temperatures_C=d.temps,support_N=d.mean_net[:,2])
        self.packet=plain(obs)
    def target_pose(self):return self.d.p('tray')
    def advance(self):
        self.d.step()
        assert self.d.tick==self.tick+1
        self.pcm=self.sound.sample(self.d)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.tick==self.d.tick and abs(self.d.t-self.tick/20)<1e-8
        self.snapshot()
    def brief(self,m):
        return {k:m[k] for k in ('joined','groups','spilled','tray_tilt_deg','existing_shift_mm')}
    def surface(self):
        fields={'/World':295.15,self.geom.ROOT+'/Board':294.15,self.geom.ROOT+'/Shelf':294.95}
        fields.update({self.geom.ACT+'/'+key:273.15+float(t) for key,t in zip(self.d.names,self.d.temps)})
        return fields
