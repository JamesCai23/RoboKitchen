"""03M rinse115 joint-only station. No fixture commands or scripted actions."""
import importlib, importlib.util, math, sys
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='03M'
def selected(payload):
    directory=Path(payload).resolve()/'task'
    name='_station_'+TASK+'_644'
    if name in sys.modules:
        if Path(sys.modules[name].__file__).parent!=directory:raise ValueError('solver source mixed')
    else:
        spec=importlib.util.spec_from_file_location(name,directory/'__init__.py',submodule_search_locations=[str(directory)])
        mod=importlib.util.module_from_spec(spec)
        sys.modules[name]=mod
        spec.loader.exec_module(mod)
    # Load only the original microphone class. No renderer or CUDA imports.
    import ast, types, wave
    file=directory/'sensors.py'
    tree=ast.parse(file.read_text())
    (audio,)=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Audio']
    code=importlib.import_module(name+'.live')
    module=types.ModuleType(name+'.microphone')
    module.__dict__.update(np=np,pi=math.pi,math=math,wave=wave,MASS=code.MASS,NAMES=code.NAMES)
    exec(compile(ast.Module(body=[audio],type_ignores=[]),str(file),'exec'),module.__dict__)
    return code,module

def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray)):return [plain(y) for y in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):raise ValueError('nonfinite '+TASK+' observation')
    return x

class Adapter:
    steps_per_tick=4
    substeps=1
    def __init__(self,host):
        self.host=host
        if host.task!=TASK:raise ValueError('wrong station')
        self.code,self.sensors=selected(host.payload)
        self.meter=self.state=self.packet=self.pcm=self.sound=None
        self.tick=0
        self.display=-1
        self.pending=False
        self.rows=[]
        self.spatial_paths=()
    def install(self):
        h=self.host
        scenes=[str(p.GetPath()) for p in h.stage.Traverse() if p.IsA(P.Scene)]
        if scenes!=['/World/Gravity']:raise RuntimeError(('unexpected physics scene',scenes))
        for path in self.code.PATH.values():
            body=P.RigidBodyAPI.Get(h.stage,path)
            if not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
                raise RuntimeError('missing dynamic actor '+path)
        self.code.prepare(h.stage)
    def ears(self):
        pos,rot=self.host.base_pose()
        return pos+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@rot.T
    def assistance(self):
        # ArmKitchen receives every substep's impulse, accumulated since hits.clear().
        # Include base or forearm nudges. Ignore self-collision and room fixtures.
        return {'/'.join(pair):20*float(value[0]) for pair,value in self.host.hits.items()
                if value[0]>0 and any(p.startswith('robot_') for p in pair)
                and any(p in self.code.PATH for p in pair)}
    def ready(self):
        if self.packet is None or self.pending or self.rows or self.host.tick!=self.tick:
            raise RuntimeError('incomplete control interval')
    def measure(self):
        self.ready()
        return {'physical':self.packet}
    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('missing PCM')
        return self.pcm
    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.state.publish()
            self.display=self.tick
    def close(self):
        if self.sound is not None:self.sound.close()
        if self.meter is not None:self.meter.subscription=None
    def start(self):
        h=self.host
        self.meter=self.code.Contacts(h.sim)
        self.state=self.code.Live(h.stage,h.sid,h.sim,h.eng,self.meter)
        self.sound=self.sensors.Audio(h.out)
        self.packet=self.snapshot()
    def durations(self):
        """Use original adaptive hull criterion, with no commanded fixture load."""
        L=self.state
        count=L.begin_control({})
        interval=.05/count
        self.first=L.n
        for _ in range(count):
            divisions=L.catch_substeps(interval)
            L.h=interval/divisions
            for _ in range(divisions):yield L.h
    def before(self,dt):
        if self.pending or self.host.tick!=self.tick or dt!=self.state.h:raise RuntimeError('substep order')
        self.state.pre({})
        self.pending=True
    def after(self,dt):
        if not self.pending or dt!=self.state.h:raise RuntimeError('unpaired solve')
        row=self.state.post()
        if row['step']!=self.first+len(self.rows)+1:raise ValueError('nonconsecutive physics')
        passive={'spring','detent','guide','cartridge','jet drag','rinse','runoff','jet impact'}
        if any(load[1] not in passive for load in row['loads']):raise ValueError('fixture load')
        if not any(load[:2]==['Latch','spring'] for load in row['loads']):raise ValueError('missing latch load')
        self.rows.append(row)
        self.pending=False
    def snapshot(self):
        L=self.state
        obs=L.values()
        locations=obs.pop('scrap_locations')
        if sorted(sum(locations.values(),[]))!=sorted(self.code.SCRAPS):raise RuntimeError('lost scrap IDs')
        for loc,key in (('filter','filter_scraps_g'),('waste','waste_g'),('transfer','transfer_scraps_g')):
            if abs(sum(1000*self.code.MASS[k] for k in locations[loc])-obs[key])>1.e-7:
                raise RuntimeError('scrap mass mismatch')
        values={k:v for k,v in obs.items() if np.isscalar(v)}
        rack={'/World/'+k:0. for k in ('Chowder','Ramen','CrossLadle')}
        speeds=[]
        for row in self.rows:
            speeds.append(float(np.linalg.norm(row['v'],axis=1).max()))
            for a,b,p,n,J,sep,c1,c2 in row['contacts']:
                if a=='/World/Rack' and b in rack:rack[b]-=J[2]
                if b=='/World/Rack' and a in rack:rack[a]+=J[2]
        reactions={k:20*max(0.,v) for k,v in rack.items()} if self.tick else {}
        cmd=self.assistance()
        return plain(dict(tick=self.tick,values=values,items={},pose=L.pose,rack_N=reactions,
            scrap_locations=locations,max_speed_m_s=max(speeds,default=float(np.linalg.norm(L.v,axis=1).max())),
            assist_N=sum(cmd.values()),support_N=min(reactions.values()) if self.tick else None,
            hand_N=cmd,temperatures_C=L.T,ears_m=self.ears(),substeps=len(self.rows),seconds=L.seconds))
    def finish_tick(self):
        if (self.pending or self.host.tick!=self.tick+1 or not self.rows or
                abs(self.state.seconds-self.host.tick/20.)>1.e-7):raise RuntimeError('wrong tick')
        self.tick=self.host.tick
        self.sound.mics=self.ears()
        self.pcm=self.sound.tick(self.rows)
        self.packet=self.snapshot()
        self.rows.clear()
    def surface(self):
        self.ready()
        L=self.state
        tags=L.fluid.p[:,7]
        wash=(tags>=1)&(tags<3)
        if wash.any() and not wash.all():raise ValueError('unresolved mixed water circuits')
        water=273.15+(19. if wash.any() else 15.)
        fields={'/World':295.15,'/World/Water':water,'/World/JetSurface':water,
                '/World/CatchWater':273.15+L.fluid.receiver.temp,'/World/LatchSpring':273.15+L.T[9]}
        fields.update({p:273.15+v for p,v in zip(self.code.PATH.values(),L.T,strict=True)})
        return fields
