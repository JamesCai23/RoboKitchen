"""05C2 salad108. Private physical station. The mobile robot alone issues actuator targets."""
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

from functools import lru_cache
@lru_cache(maxsize=2048)
def _on_body650(path,paths):
    return any(path==p or path.startswith(p+'/') for p in paths)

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
            if not _on_body650(task,paths):
                continue
            J=math.hypot(*impulse)
            if not math.isfinite(gap+J):
                raise ValueError('invalid robot contact')
            if J>0.:
                total+=J
                events.append(dict(step=row['step'],pair=[a,b],point_m=list(pos),impulse_Ns=list(impulse),gap_m=float(gap)))
    return events,total/.05


def snapshot(data):
    if type(data) is float:
        if not math.isfinite(data):raise ValueError('nonfinite sensor reading')
        return data
    if data is None or type(data) in (str,int,bool):return data
    if type(data) is np.ndarray:
        if data.dtype.kind in 'biu':return data.tolist()
        if data.dtype.kind=='f' and data.dtype.itemsize<=8:
            if not np.isfinite(data).all():raise ValueError('nonfinite sensor reading')
            return data.tolist()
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
    import os
    if 'payload' in sys.modules and Path(sys.modules['payload'].__file__).parent!=payload:
        raise RuntimeError('mixing salad revisions')
    sys.path.insert(0,str(payload.parent))
    os.environ['EN26_TRIAL_ROOT']=str(payload.parents[1])
    def selected(name):
        z=importlib.import_module('payload.'+name)
        if payload not in Path(z.__file__).parents:raise RuntimeError('salad package drift')
        return z
    return selected
    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_05C2_644'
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
    steps_per_tick=12

    def __init__(self,host):
        self.host=host
        if host.task!='05C2':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('controller')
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
        import ast
        import inspect
        import textwrap
        # Compile the selected 108 C++ contact kernel privately, even in a
        # host whose own current working directory is shared.
        c=self.code
        kernel=self.load('task.kernel')
        ns={**vars(kernel),'ROOT644':Path(self.host.root).resolve()}
        src=textwrap.dedent(inspect.getsource(kernel.Kernel.__init__))
        exec(compile(src.replace('Path.cwd()','ROOT644'),kernel.__file__,'exec'),ns)
        kernel.Kernel.__init__=ns['__init__']
        s=self.batch=c.Salad63(False,1)
        self.live=self.load('task.native')
        self.sensors=self.load('task.evidence')
        self.sound=self.sensors.Microphones()
        self.mesh=self.load('task.scene')
        # The static plate preview lacks the two selected device actors.
        # Restore precisely the controller's complete live 46-body assembly
        # and original positions in this one stage's private session.
        h=self.host
        self.layer=Usd.Stage.CreateInMemory()
        self.mesh.KITCHEN=Path(h.payload).parents[2]/'references/runtime/scenes/kitchen_05/scene.usda'
        self.world=c.kitchen(self.layer,s)
        live=self.layer.GetRootLayer()
        live.subLayerPaths.clear()
        self.layer.RemovePrim('/World/gas1')
        self.layer.RemovePrim('/World/flame1')
        h.stage.GetSessionLayer().subLayerPaths.insert(0,live.identifier)
        self.paths=[self.mesh.actor(i) for i in range(len(s.p))]
        self.paths.append('/World/gas1')
        self.initial_core=s.core.copy()
        self.peak=s.core.copy()
        self.formation=0.
        self.soaked=False
        self.jaws={}
        self.last=None
        self.issues=s.left.copy()
        self.water=s.bath
        self.salt=s.in_boat.sum()*c.GRAIN_MASS
        self.advance0=None
        from scipy.spatial.transform import Rotation
        self.rotation=Rotation
        self.previous_pos=s.p.copy()
        # Split the native 12-step loop at each simulated robot fetch.
        txt=textwrap.dedent(inspect.getsource(c.Salad63.advance))
        start=txt.index('    # Interpolate')
        stop=txt.index('    self.slip_m')
        txt=txt[:start]+'\ndef complete(self):\n'+txt[stop:]
        namespace=dict(vars(c))
        exec(compile(txt,c.__file__,'exec'),namespace)
        self.begin,self.end=namespace['advance'],namespace['complete']

    def attach(self):
        import omni.physics.tensors as tensors
        h=self.host
        h.sim.simulate(.00001,0.)
        h.sim.fetch_results()
        s=self.state=self.batch
        n=self.plant=self.live.Live(None)
        n.view=tensors.create_simulation_view('numpy',h.sid)
        n.sim=h.sim
        n.elapsed=.00001
        paths=self.paths[:-1]
        n.body=n.view.create_rigid_body_view(paths)
        ordered=list(map(str,n.body.prim_paths))
        if sorted(ordered)!=sorted(paths) or len(ordered)!=46:raise RuntimeError('salad actor binding')
        n.index=np.array([ordered.index(p) for p in paths],np.uint32)
        n.ordered=ordered==paths
        n.all=np.arange(len(paths),dtype=np.uint32)
        n.forces=np.zeros_like(s.p,np.float32)
        n.read(s)
        if np.max(abs(s.p-s.orig))>.0001:raise RuntimeError('incomplete 108 reset')
        if not np.allclose(n.body.get_masses().reshape(-1)[n.index],s.mass):raise RuntimeError('salad mass drift')
        self.jet=self.host.read('gas1')[1]
        self.touch.take()
        h.hits.clear()
        s.native=self
        s.hold[:]=False
        s.phase='robot'

    def _load650(self):
        keys=('robot_fl_link7', 'robot_fl_link8', 'robot_fr_link7', 'robot_fr_link8', 'gas1')
        read=getattr(self.host,'_read_after_fetch',None)
        self._poses650=(read(keys) if read else None) or {n:self.host.read(n) for n in keys}

    def pads(self):
        # Inner faces of the original two distal ALOHA finger collision
        # boxes (21.999 x 7.970 mm in their individual link frames).
        for side in ('fl','fr'):
            names=['robot_'+side+'_link'+n for n in ('7','8')]
            (p,r),(q,s)=[self._poses650[n] for n in names]
            a=p+r[:,1]*.000985
            b=q-s[:,1]*.000985
            axis=r[:,2]-s[:,2]
            axis/=np.linalg.norm(axis)
            yield side,names,(a+b)/2,r,float((b-a)@axis),axis,(a,b)

    def force_on_jaws(self,names,points,force):
        import carb
        for n,p in zip(names,points):
            key=PS.sdfPathToInt('/World/'+n)
            self.host.sim.apply_force_at_pos(self.host.sid,key,carb.Float3(*map(float,force/2)),
                                             carb.Float3(*map(float,p)),'Force')

    def pinch(self):
        c=self.code
        s=self.state
        s.hold[:]=False
        s.gate=None
        s.mixing=False
        s.mode='idle'
        handles={}
        for who,names,centre,R,gap,axis,points in self.pads():
            if who not in self.jaws:
                # Cross-sections in the selected 240 Hz force-coordinate
                # model. Require opposing pad contact on the same node.
                # Conservative broad phase. Potato support radii are
                # observed directly. The largest other horizontal offset is
                # .127 m at the basket with .005 m pad radius. Leave extra
                # clearance and apply the original tests in ascending order.
                reach=max(.16,float(np.max(s.rad)))
                near=np.flatnonzero((np.abs(s.p[:,0]-centre[0])<=reach)&
                                    (np.abs(s.p[:,1]-centre[1])<=reach))
                for i in near.tolist():
                    p=s.p[i]
                    if i<c.N:
                        origin=p
                        rad=s.rad[i]
                    elif i==c.BASKET:
                        offset=centre-p
                        dist=np.linalg.norm(offset[:2])
                        if dist<.01:continue
                        origin=p+np.r_[.127*offset[:2]/dist,.011]
                        rad=.005
                    elif i==c.KNIFE:
                        origin=p+[0.,-.085,.042]
                        rad=.012
                    elif i==c.SPOON:
                        origin=p+[-.065,0.,.042]
                        rad=.008
                    elif i==c.STIR:
                        origin=p+[0.,0.,.046]
                        rad=.004
                    elif i==c.SALT:
                        origin=p+[-.041,0.,.001]
                        rad=.004
                    elif i==c.PAD:
                        origin=p+[0.,0.,.066]
                        rad=.003
                    else:
                        origin=p+[0.,0.,.022]
                        rad=.021
                    off=centre-origin
                    if np.linalg.norm(off)>.99*rad or not rad<gap<=2*rad-2*abs(axis@off):continue
                    ids=[i]
                    if i<c.N and not s.cut[i//2]:ids=[i,i^1]
                    if any(s.hold[ids]):continue
                    self.jaws[who]=(ids,(s.p[ids]-centre)@R,2*rad,R.copy())
                    break
            if who not in self.jaws:continue
            ids,offset,width,rest=self.jaws[who]
            target=offset@R.T+centre
            if gap>width+.0008 or gap<0 or np.max(np.linalg.norm(target-s.p[ids],axis=1))>.035:
                del self.jaws[who]
                continue
            handles[who]=(names,points,ids)
            s.hold[ids]=True
            s.aim[ids]=target
            i=ids[0]
            tilt=float(self.rotation.from_matrix(R@rest.T).as_rotvec()[1])
            if i==c.SPOON:
                s.tilt_goal=tilt
                if np.linalg.norm(s.p[i,:2]-c.MIX[:2])<.145:s.mode='fold'
            if i==c.SALT:s.salt_goal=tilt
            if i==c.STIR:s.mixing=True
            if c.CUP<=i<=c.JUG and abs(tilt)>1.:
                # Measured tilt opens a gravity-fed outlet. No dose target.
                s.gate=(i-c.CUP,10.*abs(math.sin(tilt)),0.)
        self.handles=handles

    def passive(self,i,dt):
        s=self.state
        if i==0:
            self.before_mix=s.emulsion
            self.before_jug=s.jug.copy()
            self.begin(s)
            self.hold_peak=0.
        self._load650()
        self.pinch()
        now=self._poses650['gas1'][1]
        theta=np.linalg.norm(self.rotation.from_matrix(now@self.jet.T).as_rotvec())
        s.power=2200.*min(1.,theta/math.radians(108))
        if s.rate!=1.:raise RuntimeError('accelerated process clock')

    def integrate(self,s,f):
        # The native visual preview uses active suspension for each tool.
        # Substitute a one-sided parked base contact, no target tracking or
        # pose editing. Only the real jaw may intentionally lift a body.
        c=self.code
        dt=c.DT
        self.supports=np.zeros(len(s.p))
        for i in range(c.N,len(s.p)):
            p=s.p[i]
            if s.hold[i]:continue
            rest=s.orig[i,2] if np.linalg.norm(p[:2]-s.orig[i,:2])<.014 else .910
            m=s.effective[i]
            normal=max(0.,m*((rest-p[2])/dt-s.v[i,2])/dt-f[i,2])
            if normal>0:
                f[i,2]+=normal
                f[i,:2]+=c.clip(-m*s.v[i,:2]/dt,.45*normal)
                self.supports[i]=normal
        for names,points,ids in self.handles.values():
            force=-s.load[ids].sum(axis=0)
            self.force_on_jaws(names,points,force)
            self.hold_peak=max(self.hold_peak,float(np.linalg.norm(force)))
        self.plant.integrate(s,f)

    def advance(self,dt):
        if not math.isclose(dt,self.code.DT) or not self.pending:raise RuntimeError('wrong 05C2 step')
        s=self.state
        s.step()
        s.contacts=np.maximum(s.contact,s.contacts)

    def observe(self,i,dt):
        s=self.state
        if i==11:
            self.end(s)
            if s.tick!=self.tick+1:raise RuntimeError('salad tick mismatch')
            self.peak=np.maximum(self.peak,s.core)
            if min(s.jug)>.1 and min(self.before_jug)>.1:
                self.formation=max(self.formation,s.emulsion/.99974-self.before_mix)
            self.soaked|=bool(np.any(s.immersion>0))
        return dict(tool_support_N=self.supports[32:],lever_W=s.power,gripped=np.flatnonzero(s.hold))

    def project(self):
        s=self.state
        c=self.code
        r=c.observation(s)
        nodes=[np.flatnonzero(x).tolist() for x in r['in_vessel']]
        if self.tick:self.assist+=self.hold_peak
        portions=[sum(s.effective[i]*1000 for i in group) for group in nodes]
        coated=s.landed[:,3:6].sum(axis=1)
        halves=[i for i in range(16) if s.cut[i] and s.pen[i]>0 and s.fracture[i]>0]
        used=sum(s.mass[i*2:i*2+2].sum() for i in halves)*1000
        quantity=s.mass[:32].sum()*1000
        v=dict(cooked_potatoes=sum(s.soft.reshape(16,2).max(axis=1)>0),
               dressed_potatoes=sum(coated.reshape(16,2).sum(axis=1)>0),
               potato_boil_s=s.boil,drain_ml=s.drain,cooling_K=min(self.peak-s.core),potato_halves=2*len(halves),
               mayo_bound_g=s.landed[:,3].sum(),emulsion_formation_fraction=self.formation,
               toss_J=s.fold.sum(),chopped_parsley_g=sum(s.landed[i,6] for g in nodes[1:] for i in g),
               small_bowl_net_g=portions[2],salad_left_g=portions[1])
        lots={}
        for i,(name,unit,q) in enumerate([('shallot','count',3.),('capers','tbsp',1.),('cornichon','tbsp',2.),
                    ('mayonnaise','tbsp',3.),('olive oil','tbsp',3.),('white wine vinegar','tbsp',1.),('parsley','g',10.)]):
            left=q*s.left[i]/self.issues[i]
            lots[name]=dict(unit=unit,issued=q,used=q-left,remaining=left)
        salt=r['salt']['donor_g']
        lots['salt']=dict(unit='g',issued=self.salt,used=self.salt-salt,remaining=salt)
        water=self.water if self.soaked else self.water-s.bath
        lots['potato water']=dict(unit='ml',issued=self.water,used=water,remaining=self.water-water)
        lots['new potato']=dict(unit='g',issued=quantity,used=used,remaining=quantity-used)
        ids=[str(i) for g in nodes for i in g if i//2 in halves and coated[i]>0]
        return dict(values=v,lots=lots,served_ids=ids,max_speed_m_s=max(c.norm(s.v[:32])),
                    min_support_N=min(s.support_load),bowl_nodes=nodes,
                    centres_m=s.p,v_m_s=s.v,substeps=self.rows,cut=s.cut,depth=s.pen,fracture_J=s.fracture,
                    phase_g=s.landed,emulsion=s.emulsion,stock=s.left,grips=s.hold,temp_C=s.core,power_W=s.power)

    def publish(self):
        s=self.state
        self.world.appearance(s)
        self.world.liquids(s)

    def surface(self):
        self.ready()
        return {self.paths[i]:273.15+float(t) for i,t in enumerate(self.state.skin)}
    def listen(self):return np.ascontiguousarray(self.sound.sample(self.state))
    def release(self):self.plant=None
