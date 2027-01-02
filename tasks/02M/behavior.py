"""02M basin103 joint-only station. No fixture commands or scripted actions."""
import importlib, importlib.util, math, sys
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='02M'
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
    return importlib.import_module(name+'.live'),importlib.import_module(name+'.sensors')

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
        self.rack=[]
        self.spatial_paths=()
    def install(self):
        h=self.host
        scenes=[str(p.GetPath()) for p in h.stage.Traverse() if p.IsA(P.Scene)]
        if scenes!=['/World/Gravity']:raise RuntimeError(('unexpected physics scene',scenes))
        for path in self.code.PATHS.values():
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
                and any(p in self.code.PATHS for p in pair)}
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
        L=self.state=self.code.Live(h.stage,h.sid,h.sim,h.eng,self.meter)
        if self.code.SUB!=4 or self.code.H!=1/80:raise ValueError('unexpected step')
        self.sound=self.sensors.Audio(h.out)
        self.basin=importlib.import_module(self.code.__package__+'.basin')
        # Equal to basin103 task.host: one passive interval for rack support.
        init=[]
        for _ in range(self.code.SUB):
            L.pre({})
            h.sim.simulate(self.code.H,L.n*self.code.H)
            h.sim.fetch_results()
            sample=L.post()
            if sample['forces'] or L.q or L.brush or L.waste or self.assistance():
                raise RuntimeError('non-passive contact during reset')
            init.append(L.load)
        L.first_step=L.n
        self.packet=plain(dict(tick=0,values=L.values(),pose=L.pose,support_init_N=init))
        self.pulp=[str(p.GetPath()) for p in h.stage.GetPrimAtPath('/World').GetChildren() if p.GetName().startswith('Pulp')]
        self.liquid={str(p.GetPath()):('Pour' if p.GetName()=='Pool' else 'Outlet')
                     for p in h.stage.Traverse() if p.GetName() in ('Pool','Reservoir')}
        self.spatial_paths=(self.basin.STEEL,'/World/DrainFinish','/World/Outlet','/World/OutletMist',
                            '/World/Pour','/World/PourMist','/World/Overflow')
    def durations(self):
        yield from (self.code.H,)*4
    def before(self,dt):
        if self.pending or self.host.tick!=self.tick or dt!=self.code.H:raise RuntimeError('substep order')
        self.state.pre({})
        self.pending=True
    def after(self,dt):
        if not self.pending or dt!=self.code.H:raise RuntimeError('unpaired solve')
        L=self.state
        row=L.post()
        if row['step']!=4*self.tick+len(self.rows)+1:raise ValueError('nonconsecutive physics')
        if any(f[1] in ('carry','orient','valve') for f in row['forces']):raise ValueError('fixture load')
        dist=[[1000*math.dist(L.pos[k],(*self.code.SLOTS[j],z)) for j in (0,2)]
              for k,z in [('Jug',.856),('Funnel',.807)]]
        load=[[L.saddle_load(k,j) for j in range(3)] for k in ('Jug','Funnel','Existing')]
        self.rack.append(dict(step=row['step'],distance_mm=dist,load_N=load))
        row['contacts']=row['contacts'].materialize()
        self.rows.append(row)
        self.pending=False
    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or len(self.rows)!=4:raise RuntimeError('wrong tick')
        self.tick=self.host.tick
        self.sound.mics=self.ears()
        self.pcm=self.sound.tick(self.rows)
        self.packet=plain(dict(tick=self.tick,values=self.state.values(),pose=self.state.pose,
            command=self.assistance(),rack_steps=self.rack,ears_m=self.sound.mics))
        self.rows.clear()
        self.rack.clear()
    def surface(self):
        self.ready()
        T=self.state.T
        fields={'/World':295.15}
        fields.update({'/World/'+k:273.15+v for k,v in T.items()})
        fields.update({p:273.15+T['Pulp'] for p in self.pulp})
        fields.update({p:273.15+T[k] for p,k in self.liquid.items()})
        for path in self.spatial_paths:fields.setdefault(path,295.15)
        fields['/World/Jug/Form/Beads']=273.15+T['Pour']
        fields['/World/Funnel/Form/Beads']=273.15+T['Outlet']
        return fields
    def surface_at(self,path,xyz):
        self.ready()
        if path not in self.spatial_paths:raise KeyError(path)
        if path in self.spatial_paths[:2]:
            return 273.15+self.basin.sample(self.state.basin_C,xyz[:,:2])
        key=path.split('/')[-1].replace('Mist','').lower()
        sections=self.basin.air_sections(self.state).get(key)
        if sections:return 273.15+self.basin.stream_temperature(sections,xyz)
        return np.full(len(xyz),self.surface()[path])
