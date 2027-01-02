"""10E dairy4. Passive CPU PhysX coupling to host638. No scripted task controls."""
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
    name='_rk_10E_644'
    if name not in sys.modules:
        ns=ModuleType(name)
        ns.__path__=[str(path)]
        ns.__file__=str(path/'__init__.py')
        sys.modules[name]=ns
    if sys.modules[name].__path__!=[str(path)]:
        raise RuntimeError('mixed native solver directories')
    code=importlib.import_module(name+'.live')
    if code.SUB!=4 or not math.isclose(code.H,.0125):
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
    """dairy4 damped pulses, door and leaf excitation, moving mast ears."""
    def __init__(self,code):
        self.code=code
        self.delay=np.zeros((7,2048))
        self.last=None
        self.samples=np.arange(1.,2401.)
        self.times=np.arange(-2047.,2401.)
        self.rng=np.random.default_rng(1014)
        self.tail=np.zeros((7,7200))
        # Stiffness sets attack bandwidth. Filled paperboard, wet blades,
        # hollow HDPE, rubber feet and a metal catch dissipate energy differently.
        self.mode=[]
        self.gain=(.55,.55,.55,.29,.53,.75,.84)
        t=np.arange(4800)/48000
        specs=((340,.010,1250),(360,.009,1320),(352,.009,1290),
               (170,.005,670),(246,.012,1070),(82,.015,390),(768,.014,3250))
        for i,(f,decay,bandwidth) in enumerate(specs):
            noise=self.rng.normal(size=len(t))
            axis=np.arange(-64,65)/48000
            smooth=np.exp(-.5*(axis*2*np.pi*bandwidth)**2)
            grain=np.convolve(noise,smooth/np.linalg.norm(smooth),'same')
            # The short pressure pulse has no sustained fundamental. Two
            # heavily damped modes colour the latch and crate radiators.
            attack=1-np.exp(-t/(.00038 if i==6 else .0018))
            pressure=2*np.pi*f*t*np.exp(1-2*np.pi*f*t)
            resonance=(.34 if i==6 else .12 if i==4 else .047)*np.sin(2*np.pi*f*t)*np.exp(-2*t/decay)
            self.mode.append(attack*(.28*grain*np.exp(-t/decay)+resonance)+.59*pressure)
        self.strain=0.;self.speed=np.zeros(7);self.prev_gap=.2

    def waves(self,steps):
        for j,r in enumerate(steps):
            start=j*600
            for i,val in enumerate(r['normal_Ns']):
                impact=min(val,self.code.KG[i]*self.speed[i]) if self.speed[i]>.028 else 0.
                self.speed[i]=max(0.,-r['v'][i,2])
                if i==6:
                    g=r['seal_m'][1]
                    if self.prev_gap>0>=g:impact+=.31*abs(r['rad_s'][6,2])
                    self.prev_gap=g
                if impact:
                    pulse=self.mode[i]
                    self.tail[i,start:start+len(pulse)] += pulse*self.gain[i]*math.tanh(impact*6)
            speed=abs(r['rad_s'][6,2])
            e=abs(self.strain-r['strain'])
            self.strain=r['strain']
            self.tail[3,start:start+600]+=self.rng.normal(size=600)*(e*2)
            self.tail[6,start:start+600]+=self.rng.normal(size=600)*(.004*speed)
        source=self.tail[:,:2400].copy()
        self.tail[:,:-2400]=self.tail[:,2400:]
        self.tail[:,-2400:]=0.
        return source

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
        if host.task!='10E':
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
        stage=self.host.stage
        check_stage(stage,self.code)
        self.code.prepare(stage)
        # Native thermal groups by actual visible mesh name. Group compact
        # prefixes for the cabinet, each pack and individual leaves.
        self.groups={}
        for p in stage.Traverse():
            path=str(p.GetPath())
            components=path.split('/')
            if len(components)<3:continue
            obj=components[2]
            sec=components[-1]
            if obj in self.code.V:
                region=int(sec.startswith(('Foot','Floor','Runner','Panel2','Bellows','Stem')))
                if region or len(components)==3:self.groups[path]=(self.code.V.index(obj),region)
            elif obj in ('SideBySide','dairy','produce'):
                i=0 if sec in ('Panel11','Panel12','dairy') else 1 if sec in ('Panel9','Panel10','produce') else 2
                if len(components)==3 or i!=2:self.groups[path]=(None,i)

    def start(self):
        if self.meter is not None:raise RuntimeError('duplicate start')
        h=self.host
        self.meter=self.code.Meter(h.sim)
        self.state=self.code.Live(h.stage,h.sid,h.sim,h.eng,self.meter)
        if list(self.state.days)!=self.code.DAYS or self.state.days[0]>=min(self.state.days[1:]):
            raise ValueError('wrong stock dates')
        self.packet=self.project()

    def passive(self):
        self.state.pre({})
        if self.state.squeeze or any(label!='magnetic seal' for _,label,_,_ in self.state.loads):
            raise RuntimeError('nonpassive task command')

    def radiators(self,row):
        # The metered post-fetch pose already contains all seven bodies.
        if row['pose'].shape!=(7,7):raise ValueError('invalid stock body count')

    def project(self):
        L=self.state
        items={}
        for i,name in enumerate(self.code.V[:4]):
            source=self.code.PATHS[name]+'/'
            shelf='/World/SideBySide/Collider'+('11' if i<3 else '9')
            J=sum(math.hypot(*imp) for row in self.rows for a,b,_,_,imp,_ in row['contacts']
                  if (a.startswith(source) and b==shelf) or (b.startswith(source) and a==shelf))
            zone=('dairy_shelf' if i<3 else 'produce_shelf') if J else '-'
            # Live checks each reset pose against START before we expose
            # identity. The reset is pre-contact, with no integrated impulse.
            if not self.tick:zone='dairy_shelf' if i==0 else 'crate'
            items[name]=dict(kind='milk_carton' if i<3 else 'napa_cabbage',
                             origin=name,zone=zone,support_N=J/.05)
        contacts,assist=interactions(self.rows,self.code.PATHS.values())
        result=dict(tick=self.tick,values=L.values(),items=items,days=L.days,
                    pose=L.pose,temperature_C=L.T,shelf_C=L.buf,
                    seal_m=L.gaps,strain=L.compression,damage=L.damage,
                    robot_contacts=contacts)
        if self.tick:
            result.update(assist_N=assist,support_N=min(v['support_N'] for v in items.values()),
                 normal_Ns=[r['normal_Ns'] for r in self.rows],passive_work_J=[r['work_J'] for r in self.rows])
        return snapshot(result)

    def publish(self):
        self.state.publish()

    def surface(self):
        self.ready()
        L=self.state
        return {path:273.15+float(L.buf[j] if i is None else L.T[i,j])
                for path,(i,j) in self.groups.items()}

    def close(self):
        if self.meter is not None:
            self.meter.subscription=None
            self.meter=None
        self.state=None
