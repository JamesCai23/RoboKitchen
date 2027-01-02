"""07E shelf104. Passive CPU PhysX coupling to host638. No scripted task controls."""
from __future__ import annotations
import importlib
import math
from pathlib import Path
import sys
from types import ModuleType
import numpy as np
from pxr import UsdPhysics as P, Usd, UsdGeom, Vt


def selected(payload):
    path=Path(payload)/'task'
    name='_rk_07E_644'
    if name not in sys.modules:
        ns=ModuleType(name)
        ns.__path__=[str(path)]
        ns.__file__=str(path/'__init__.py')
        sys.modules[name]=ns
    if sys.modules[name].__path__!=[str(path)]:
        raise RuntimeError('mixed native solver directories')
    code=importlib.import_module(name+'.dynamics')
    if code.SUB!=4 or not math.isclose(code.STEP,.0125):
        raise RuntimeError('wrong solver frequency')
    return code


def check_stage(stage,code):
    scenes=[p for p in stage.Traverse() if p.IsA(P.Scene)]
    if len(scenes)!=1:
        raise RuntimeError('expected one scene')
    for name,path in code.PATHS.items():
        p=stage.GetPrimAtPath(path)
        if not p or not p.HasAPI(P.RigidBodyAPI):
            raise RuntimeError('missing active rigid body '+path)
        body=P.RigidBodyAPI(p)
        if body.GetKinematicEnabledAttr().Get() or not body.GetRigidBodyEnabledAttr().Get():
            raise RuntimeError('disabled or kinematic task body '+path)
        if not any(c.HasAPI(P.CollisionAPI) for c in Usd.PrimRange(p)):
            raise RuntimeError('body without colliders '+path)
        for q in p.GetChildren():
            if q.IsA(P.Joint) and not P.Joint(q).GetJointEnabledAttr().Get():
                raise RuntimeError('disabled passive joint '+str(q.GetPath()))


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

class Sound:
    """shelf104 impact and flow modes. Robot pressure replaces external grip force."""
    def __init__(self,code):
        from scipy.signal import butter
        self.code=code
        self.keys=code.NAMES
        self.index={name:i for i,name in enumerate(self.keys)}
        self.delay=np.zeros((len(self.keys),2048))
        self.last=None
        self.samples=np.arange(1.,2401.)
        self.times=np.arange(-2047.,2401.)
        self.rng=np.random.default_rng(7075)
        self.previous={}
        self.pressure=np.zeros(2)
        self.ring=np.zeros((len(self.keys),6600))
        self.band=butter(2,[460,8200],fs=48000,btype='bandpass',output='sos')
        self.memory=np.zeros((4,2,2))
        t=np.arange(4000)/48000.
        self.mode={}
        for name in self.keys:
            f={'Chiller':212,'Shelf':1125,'Holder':445,'Intact':345,'Leaker':320}.get(name,690)
            self.mode[name]=(.32*np.sin(2*np.pi*f*t)+.115*np.sin(2*np.pi*2.73*f*t))*np.exp(-t*76)

    def waves(self,steps):
        from scipy.signal import sosfilt
        for j,row in enumerate(steps):
            start=j*600
            for name,J in row['impacts'].items():
                amp=max(0.,J-self.previous.get(name,0)-self.code.MASS[name]*9.81*.0125*.20)
                self.previous[name]=J
                if amp>=.003:
                    self.ring[self.index[name],start:start+4000]+=np.tanh(2.6*amp)*self.mode[name]
            # Separate moving carton radiators, tap flow and shelf film/cloth.
            pressure=np.zeros(2)
            for a,b,_,_,_,_,J,_ in row['contacts']:
                if a.startswith('/World/robot_') or b.startswith('/World/robot_'):
                    for i,k in enumerate(('Leaker','Intact')):
                        if self.code.PATHS[k] in (a,b):pressure[i]+=math.hypot(*J)*80
            paper=.035*np.tanh(abs(pressure-self.pressure)*.25)
            self.pressure=pressure
            for i,(name,amplitude) in enumerate([('Leaker',paper[0]),('Intact',paper[1]),
                    ('WaterValve',row['q']*.00072),('Shelf',math.sqrt(row['hits'])*.034+row['wipe'])]):
                if amplitude==0. and not self.memory[i].any():continue
                noise,self.memory[i]=sosfilt(self.band,self.rng.normal(0,1,600)*amplitude,zi=self.memory[i])
                self.ring[self.index[name],start:start+600]+=noise
        out=self.ring[:,:2400].copy()
        self.ring[:,:-2400]=self.ring[:,2400:]
        self.ring[:,-2400:]=0.
        return out

    def render(self,steps,ears):
        ears=np.asarray(ears)
        if len(steps)!=4 or ears.shape!=(4,2,3) or not np.isfinite(ears).all():
            raise ValueError('unmatched source and ear positions')
        source=self.waves(steps)
        xyz=np.asarray([r['pose'] for r in steps])[:,:,:3]
        distances=np.linalg.norm(xyz[:,:,None,:]-ears[:,None,:,:],axis=-1).clip(.10)
        if not np.isfinite(distances).all() or distances.max()*48000/343 > 2047:
            raise ValueError("source outside acoustic delay buffer")
        if self.last is None:
            self.last=distances[0]
        knots=np.concatenate((self.last[None],distances))
        self.last=distances[-1].copy()
        audio=np.zeros((2400,2))
        for i,wave in enumerate(source):
            buf=np.concatenate((self.delay[i],wave))
            self.delay[i]=wave[-2048:]
            if not buf.any():
                continue
            for channel in range(2):
                r=np.interp(self.samples,(0.,600.,1200.,1800.,2400.),knots[:,i,channel])
                audio[:,channel]+=np.interp(self.samples-r*(48000/343),self.times,buf)/(.4+r)
        return np.rint(np.tanh(audio)*32767).astype("<i2")




class Adapter:
    steps_per_tick=4
    substeps=1

    def __init__(self,host):
        self.host=host
        if host.task!='07E':
            raise ValueError('wrong task')
        self.code=selected(host.payload)
        self.sound=Sound(self.code)
        self.meter=None
        self.state=None
        self.tick=0
        self.display=-1
        self.pending=False
        self.rows=[]
        self.ears=[]
        self.pcm=None
        self.packet=None

    def before(self,dt):
        if (self.state is None or self.pending or len(self.rows)>=4 or self.host.tick!=self.tick
                or not math.isclose(dt,1/80,rel_tol=1e-10)):
            raise RuntimeError('unexpected substep')
        self.pending=True
        self.passive()

    def after(self,dt):
        if not self.pending or not math.isclose(dt,1/80,rel_tol=1e-10):
            raise RuntimeError('fetch without matching native substep')
        row=self.state.post()
        if row['step']!=4*self.tick+len(self.rows)+1:
            raise RuntimeError('stale native sample')
        self.radiators(row)
        self.rows.append(row)
        base,U=self.host.base_pose()
        self.ears.append(base+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@U.T)
        self.pending=False

    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or len(self.rows)!=4:
            raise RuntimeError('four native substeps required')
        self.tick=self.host.tick
        self.packet=self.project()
        self.packet['ears_m']=np.asarray(self.ears).tolist()
        self.pcm=self.sound.render(self.rows,self.ears)
        self.rows.clear()
        self.ears.clear()

    def ready(self):
        if self.packet is None or self.pending or self.rows or self.host.tick!=self.tick:
            raise RuntimeError('uncommitted measurement')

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
        if self.pcm is None:
            raise RuntimeError('no completed sound interval')
        return self.pcm

    def install(self):
        check_stage(self.host.stage,self.code)
        self.spatial_paths=tuple(self.code.FILM_PATHS[k] for k in ('MilkFilm','WaterFilm'))
        self.bellows=importlib.import_module(self.code.__package__+'.scene').bellows
        self.folds={side:UsdGeom.Mesh.Get(self.host.stage,'/World/SealMount'+side+'/Bellows')
                    for side in ('Latch','Hinge')}
        self.fold_pos={}

    def start(self):
        if self.meter is not None:raise RuntimeError('duplicate start')
        h=self.host
        self.meter=self.code.Contacts(h.sim)
        self.state=self.code.Live(h.stage,h.sid,h.sim,h.eng,self.meter)
        if not math.isclose(self.state.angle('Chiller'),92,abs_tol=.001):
            raise ValueError('expected authored door reset')
        for name in self.code.NAMES:
            if name!='Chiller' and math.dist(self.state.p[name],self.code.START[name])>.0002:
                raise ValueError('wrong body reset '+name)
        self.packet=self.project()

    def passive(self):
        if not self.rows:self.state.update_masses()
        self.state.pre({})
        if any(load[4] not in ('milk_impact','rinse_impact','seal_magnet') for load in self.state.forces):
            raise RuntimeError('nonpassive task force')

    def radiators(self,row):
        L=self.state
        row['pose']=L.last_state.copy()
        row['wipe']=min(.045,np.linalg.norm(L.v['Cloth'])*.16) if ('Cloth','Shelf') in L.pairs else 0.

    def project(self):
        L=self.state
        vals=L.values()
        contacts,assist=interactions(self.rows,self.code.PATHS.values())
        # The native release predicate requires an empty command. A
        # load-bearing robot contact at *any* native substep prevents it.
        cmd={'robot_assist_N':assist} if assist>0. else {}
        return snapshot(dict(tick=self.tick,values=vals,command=cmd,robot_contacts=contacts,
            assist_N=assist,pose={k:[*L.p[k],*L.q[k]] for k in self.code.NAMES},
            temperature_C=L.f.T,thermal_exchange_J=L.f.thermal_exchange_J,balance=L.f.balance(),
            reservoirs={k:getattr(L.f,k) for k in ('stock','milk','water','pan','abs_milk','abs_water',
                  'waste_milk','waste_water','escaped_water','dissolved','eggs','escaped','rinse','feed','neck')},
            tap_ml_s=L.f.q,airborne_rinse_ml=sum(ml for age,ml in L.f.stream),
            native_mass_kg={k:float(L.native_mass[i,0]) for k,i in L.body_index.items()},
            cup_occupancy=L.cup_occupancy,seals=L.seals,rail_vertical_N=L.rail_load,
            gasket_normal_N=L.seal_load,contact_pairs=sorted(L.pairs),
            pan_contacts=sorted(getattr(L,'support',())),passive_work_J=L.work))

    def publish(self):
        L=self.state
        L.f.publish(L)
        for side,g in self.folds.items():
            p=L.p['Strike'+side]
            if abs(self.fold_pos.get(side,0.)-p[1])>1.e-6:
                g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(self.bellows(*p)))
                self.fold_pos[side]=p[1]

    def surface(self):
        self.ready()
        f=self.state.f
        paths={**self.code.PATHS,**self.code.FILM_PATHS}
        paths.update({k:'/World/'+k for k in f.static_mass})
        groups={}
        for name,T in f.T.items():
            root,sep,child=name.partition('/')
            path=paths[root]+sep+child
            groups[path]=273.15+float(T)
        for side in self.folds:
            groups['/World/SealMount'+side+'/Bellows']=273.15+float(f.T['Strike'+side])
        return groups

    def surface_at(self,path,xyz):
        self.ready()
        if path not in self.spatial_paths:raise KeyError(path)
        # Native wet mesh triangles in shelf coordinates. The sensor supplies
        # the current depth-reprojected hit positions, in world metres.
        L=self.state
        surf=L.f.surface
        temp=surf.temperature(L.f.T['Shelf'])
        x,y=((np.asarray(xyz)-L.p['Shelf'])@L.R['Shelf'][:,:2]).T
        gx=np.clip((x-surf.x[0])/surf.dx,0.,len(surf.x)-1.000001)
        gy=np.clip((y-surf.y[0])/surf.dx,0.,len(surf.y)-1.000001)
        i=gx.astype(int)
        j=gy.astype(int)
        u=gx-i
        v=gy-j
        return (273.15+(1-np.maximum(u,v))*temp[j,i]+np.maximum(0,u-v)*temp[j,i+1]
                +np.minimum(u,v)*temp[j+1,i+1]+np.maximum(0,v-u)*temp[j+1,i])

    def close(self):
        if self.meter is not None:
            self.meter.sub=None
            self.meter=None
        if self.state is not None:
            self.state.body_view=None
            self.state.sim_view=None
            self.state=None
