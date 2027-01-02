"""04M broth103 joint-only station. No fixture commands or scripted actions."""
import importlib, importlib.util, math, sys
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='04M'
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
    ray_footprint=True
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
        if self.meter is not None:self.meter.sub=None
    def start(self):
        import os, subprocess
        h=self.host
        self.meter=self.code.Contacts(h.sim)
        self.state=self.code.Live(h.stage,h.sid,h.sim,h.eng,self.meter)
        if self.code.SUB!=4 or self.code.H!=1/80:raise ValueError('unexpected step')
        self.sound=self.sensors.Audio(h.out)
        self.sound.tail=np.zeros((16384,2))
        # Native parcel hit registration. Keep all build products private.
        lib=h.out/'jet_bounds.so'
        subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',
                        str(h.payload/'task/jet_bounds.cpp'),'-o',str(lib)],check=True,
                       env=dict(os.environ,TMPDIR=str(h.out)))
        os.environ['JET_LIB']=str(lib)
        self.sensors.jet.jet_bounds.load()
        self.packet=plain(dict(tick=0,pose=self.state.pose,values=self.state.values()))
        self.grip=[str(p.GetPath()) for p in h.stage.Traverse()
                   if str(p.GetPath()).startswith('/World/stockpot/')
                   and (p.GetName()=='Handle' or p.GetName().startswith('Rib'))]
        self.spatial_paths=()
    def durations(self):
        yield from (self.code.H,)*4
    def before(self,dt):
        if self.pending or self.host.tick!=self.tick or dt!=self.code.H:raise RuntimeError('substep order')
        self.state.pre({})
        self.pending=True
    def after(self,dt):
        if not self.pending or dt!=self.code.H:raise RuntimeError('unpaired solve')
        row=self.state.post()
        if row['n']!=4*self.tick+len(self.rows)+1:raise ValueError('nonconsecutive physics')
        if any(load[1] not in ('water','hinge') for load in row['loads']):raise ValueError('fixture load')
        self.rows.append(row)
        self.pending=False
    def render_sound(self,ears):
        # Reuse native modal excitation and contact velocities, replacing the
        # static world-X crossfade with propagation to the moving mast.
        snd=self.sound
        noise=snd.rng.standard_normal((4,600,4))
        snd.impact_closing.fill(0.)
        for j,row in enumerate(self.rows):
            def emit(p,samples):
                for ch,dist in enumerate(np.linalg.norm(ears-p,axis=1)):
                    start=600*j+round(48000*dist/343)
                    if start+len(samples)>len(snd.tail):raise RuntimeError('audio delay buffer')
                    snd.tail[start:start+len(samples),ch]+=samples*(.52/max(.15,dist))
            inc=row['impulse']-snd.prev
            snd.prev=row['impulse']
            candidates=np.flatnonzero(inc>.003)
            if len(candidates):snd.impact_closing[j]=snd.closing_speeds(row['contacts'],candidates)
            for i in candidates:
                speed=snd.impact_closing[j,i]
                gain=speed/np.hypot(speed,snd.modal_speed[i])
                emit(row['pose'][i,:3],.38*np.tanh(7*(inc[i]-.003))*gain*snd.modes[i])
            snd.previous_position[:-1]=row['pose'][:,:3]
            snd.previous_linear[:-1]=row['v']
            snd.previous_angular[:-1]=row['w']
            k=noise[j]
            emit(self.code.BOWL,(.026*np.sqrt(row['impact'])+.012*np.sqrt(row['flux']))*(.7*k[:,0]+.3*k[:,1]))
            emit(row['pose'][4,:3],.35*np.sqrt(row['friction'])*k[:,1])
            emit(self.code.CADDY,.018*np.sqrt(row['waste_hit'])*k[:,2])
            emit(row['pose'][5,:3],.027*abs(row['v'][5,1])*k[:,2])
            for i in (6,7):emit(row['pose'][i,:3],.002*abs(row['w'][i,0])*k[:,3])
        pcm=np.rint(32767*np.tanh(snd.tail[:2400])).astype('<i2')
        snd.tail[:-2400]=snd.tail[2400:]
        snd.tail[-2400:]=0.
        snd.wav.writeframesraw(pcm.tobytes())
        return pcm
    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or len(self.rows)!=4:raise RuntimeError('wrong tick')
        self.tick=self.host.tick
        ears=self.ears()
        self.pcm=self.render_sound(ears)
        self.packet=plain(dict(tick=self.tick,values=self.state.values(),pose=self.state.pose,
            command=self.assistance(),ears_m=ears,impulses_Ns=[r['impulse'] for r in self.rows],
            liquid_ml=self.rows[-1]['ml'],temperatures_C=self.state.fields()))
        self.rows.clear()
    def surface(self):
        self.ready()
        L=self.state
        fields={'/World':295.15,'/World/pool':273.15+L.water.temp,'/World/recovered':273.15+L.water.dest}
        fields.update({p:273.15+v for p,v in zip(self.code.PATHS.values(),L.T[:,1],strict=True)})
        fields.update({'/World/'+k:273.15+v for k,v in L.fixed.items()})
        fields.update({'/World/'+self.code.soil(i):273.15+v for i,v in enumerate(L.soil.C)})
        fields.update({p:273.15+L.fixed['grip'] for p in self.grip})
        # A jet hit unresolved against the measured surface remains invalid.
        fields['/World/jet']=0.
        self.spatial_paths=('/World/jet',) if L.water.parcels else ()
        return fields
    def surface_at(self,path,xyz,tolerance):
        self.ready()
        if path!='/World/jet':raise KeyError(path)
        L=self.state
        uv,_=self.sensors.jet.surface_coordinate(L.surface_points['jet'],L.water.jet_arc,xyz,tolerance)
        heat=np.zeros(len(uv))
        ok=np.isfinite(uv)
        owners=np.searchsorted(L.water.jet_boundaries,uv[ok])
        heat[ok]=273.15+np.array([r[3] for r in L.water.parcels])[owners]
        return heat
