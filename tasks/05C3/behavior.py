"""05C3 lentil111. Private physical station. The mobile robot alone issues actuator targets."""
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
    import subprocess
    src=task
    task=Path(host.root)/'material53'
    task.mkdir()
    for n in ('kitchen.py','form.py','surface_cpu.py','surface.c','stage.py','sound.py'):
        shutil.copy(src/n,task/n)
    subprocess.run(['cc','-O3','-fPIC','-shared',str(task/'surface.c'),'-lm','-o',str(task/'surface.so')],check=True)
    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_05C3_644'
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
        if host.task!='05C3':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('kitchen')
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
        import inspect,textwrap
        from scipy.spatial.transform import Rotation
        c=self.code
        self.rotate=Rotation
        self.scene=self.load('stage')
        self.paths=[self.scene.actor(k) for k in c.keys+self.scene.stations]+['/World/gas'+str(i) for i in range(4)]
        self.mics=self.load('sound').Mic()
        self.current=None
        self.batch=c.Kitchen(steps=12)
        # Split only after a real fetch. Force, thermal, inventory and
        # contact logic remain in the selected 05C3 single-control step.
        ns=dict(vars(c))
        src=textwrap.dedent(inspect.getsource(c.Kitchen.step))
        word='self.rig.step(k,target,mass,external,self.h)'
        if src.count(word)!=1:raise RuntimeError('unknown kitchen')
        exec(compile(src.replace(word,word+';yield j'),c.__file__,'exec'),ns)
        self.control=ns['step']
        ns=dict(vars(self.scene))
        src=textwrap.dedent(inspect.getsource(self.scene.Native.__init__))
        src=src[:src.index('    from omni.physxfabric.bindings')]+src[src.index('    self.t=0.'):]
        exec(compile(src,self.scene.__file__,'exec'),ns)
        self.N=type('Native53',(self.scene.Native,),{'__init__':ns['__init__']})

    def attach(self):
        h=self.host
        s=self.state=self.batch
        self.plant=self.N(h.stage,s)
        self.plant.tensor_step=None
        self.zero=[h.read('gas'+str(i))[1] for i in range(4)]
        self._ear652=None
        self.initial=s.read()
        self.touch.take()
        h.hits.clear()

    def _load650(self):
        keys=('robot_fl_link7', 'robot_fl_link8', 'robot_fr_link7', 'robot_fr_link8', 'gas0', 'gas1', 'gas2', 'gas3')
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

    def command(self):
        c=self.code
        s=self.state
        self._load650()
        valves=[]
        for i,zero in enumerate(self.zero):
            now=self._poses650['gas'+str(i)][1]
            a=np.linalg.norm(self.rotate.from_matrix(now@zero.T).as_rotvec())
            valves.append(min(1.,a/math.radians(108)))
        s.stockheat=bool(valves[0]>.04)
        s.burn=valves[1]
        s.warm=max(valves[2:])
        s.stir=s.motor=False
        self._switch650=None
        self._ear652=None
        s.gate=None
        for who,names,x,R,gap,axis,points in self.pads():
            if self.current is not None and self.current[0]!=who:continue
            if self.current is None:
                for j,k in enumerate(c.keys):
                    p=s.rig.x[j]
                    h=c.height[j]
                    if k in ('stock','milk'):
                        # Dorsal limb of the existing form.py 'ear': a
                        # 4.5 mm radius pipe along the slightly tapered wall.
                        # Test both measured jaw faces against that segment
                        # in the currently pitched vessel coordinates.
                        low=np.array([c.radius[j]+.028,0.,.40*h])
                        high=np.array([c.radius[j]+.026,0.,.78*h])
                        d=high-low
                        th=s.rig.pitch[j]
                        local=c.rotate(np.asarray(points)-p,-th)
                        u=(local-low)@d/(d@d)
                        z=local-low-u[:,None]*d
                        if (.001<gap<=.009 and np.min(u)>=0. and np.max(u)<=1.
                                and abs(axis[1])>.92 and z[0,1]*z[1,1]<0.
                                and max(np.linalg.norm(z,axis=1))<=.0045):
                            self.current=who,j,R.T@(p-x),R.copy(),.009
                            break
                        if k=='stock':continue
                    if not 0<=x[2]-p[2]<=h or abs(axis[2])>.3:continue
                    delta=x[:2]-p[:2]
                    rad=c.radius[j]
                    if not rad<gap<=2.*rad-2*abs(axis[:2]@delta):continue
                    if np.linalg.norm(delta)>.85*rad:continue
                    self.current=who,j,R.T@(p-x),R.copy(),2*rad
                    break
            if self.current is None:continue
            _,j,off,rest,width=self.current
            target=x+R@off
            if gap>width+.001 or gap<0 or np.linalg.norm(target-s.rig.x[j])>.045:
                self.current=None
                continue
            k=c.keys[j]
            s.rig.angle_goal=-self.rotate.from_matrix(R@rest.T).as_rotvec()[1]
            if width==.009:
                self._ear652=dict(carrier=k,gap_m=gap,points_m=points,target_m=target,
                                  feedback_error_m=target-s.rig.x[j],pitch_request_rad=s.rig.angle_goal)
            s.stir=k=='paddle'
            # 111 form.py models the blender button as an ellipsoid on
            # the +X face. Convert both measured pad points into this
            # tool's pitching frame. No proximity or submersion shortcut.
            if k=='blender':
                th=s.rig.pitch[j]
                ct,st=math.cos(th),math.sin(th)
                local=(np.asarray(points)-s.rig.x[j])@np.array([[ct,0.,-st],[0.,1.,0.],[st,0.,ct]])
                d=(local-np.array([.018,0.,.232]))/np.array([.004,.010,.022])
                on=np.sum(d*d,axis=1)<=1.
                opposed=(local[0,0]*local[1,0]<0 and 0.<gap<=.044)
                s.motor=bool(opposed and np.any(on))
                self._switch650=dict(pad_local_m=local,gap_m=gap,pressed=s.motor)
            if k in c.tips and abs(s.rig.pitch[j])>1.:
                s.gate=k
                s.to_go=s.load()[j]
            self.active_jaw=(names,points,j)
            return k,target
        return None,None

    def passive(self,i,dt):
        if not i:
            k,target=self.command()
            self._target652=target
            self.runner=self.control(self.state,k,target,factor=1)
        if i and self.current:
            names,pts,j=self.active_jaw
            if self.current[-1]==.009:
                # At 240 Hz the hand can sag under a 1.342 kg kettle. Keep
                # the actuator feedback point and its equal reaction co-located.
                # Only the hand-pad coordinates change. Rig.step computes the
                # clamped six-DOF wrench, unchanged between calls.
                who,j,off,rest,width=self.current
                self._load650()
                _,names,x,R,gap,axis,pts=next(z for z in self.pads() if z[0]==who)
                self._target652[:]=x+R@off
                self.state.rig.angle_goal=-self.rotate.from_matrix(R@rest.T).as_rotvec()[1]
            self.force_on_jaws(names,pts,-self.state.rig.load[j])
        self.index=i

    def advance(self,dt):
        if not self.pending or not math.isclose(dt,self.code.dt):raise RuntimeError('bad native rate')
        if next(self.runner)!=self.index:raise RuntimeError('missing 05C3 increment')

    def observe(self,i,dt):
        s=self.state
        if i==11:
            if next(self.runner,None) is not None:raise RuntimeError('extra step')
        return dict(support_N=self.plant.support.copy(),tools=s.rig.x.copy())

    def project(self):
        s=self.state
        a=s.read()
        if getattr(self,'_switch650',None) is not None:a['blender_switch']=self._switch650
        if self._ear652 is not None:
            a['ear_contact']={**self._ear652,'pitch_rad':s.rig.pitch[self.current[1]],'load_N':s.rig.load[self.current[1]],
                              'torque_Nm':s.rig.twist[self.current[1]]}
        a['depth_m']=s.depth()
        a['rotor_offset_m']=s.rig.pos('blender')-self.code.P
        a['outflow_g']=getattr(s,'outflow',None)
        raw=self.initial
        if s.tick!=self.tick:raise RuntimeError('clock')
        if abs(a['mass_error_g'])>1.e-4:raise RuntimeError('mass')
        p=a['pot_g']
        b=a['bowl_g']
        wet=a['wet']
        rig=a['supported']
        servings=[j for j in range(4) if wet[j]['cell_g']>0 and b[j][3]>0 and b[j][4]>0]
        breads=[i for i,z in enumerate(a['bread_xyz']) if math.dist(z,rig['xyz'][i+1]+np.array([0.,.16,-.004]))<.004]
        v=dict(cooked_lentils_g=p[4]*a['softened'],blended_soup_ml=math.fsum(p)*(1.-a['mean_uncut'])/1.028,
          reserved_spices_g=sum(a['saved_g'][:2]),grated_carrot_g=p[3],
          boiling_stock_g=p[5]*float(a['boil_g_s']>0),lentil_simmer_s=a['holding_s'],
          swollen_lentils_g=a['hydrated_g']+(p[4] if a['swelling']>1 else 0.),blender_work_J=a['blade_work_J'],
          puree_g=(p[3]+p[4])*(1-a['mean_uncut']),filled_bowls=len(servings),
          yogurt_on_soup_g=sum(b[i][8] for i in servings),
          reserved_spices_on_soup_g=sum(max(0.,sum(b[i])-wet[i]['soup_g']-b[i][8]) for i in servings),
          warmed_naans_g=1000*sum(a['carrier_kg'][i+14] for i in breads if a['bread_C'][i]>raw['bread_C'][i]))
        v['toasted_spices_g']=a['toast']*(sum(p[:2])+v['reserved_spices_g'])
        lots={}
        for i,(name,unit,g) in enumerate([('cumin seed','tsp',2.1),('chilli flakes','g',1.),('olive oil','tbsp',13.65),
          ('carrot','g',1.),('split red lentils','g',1.),('vegetable stock','ml',1.),('milk','ml',1.03),
          ('salt','g',1.),('plain yogurt','g',1.)]):
            base=raw['issued_left_g'][i]
            rest=a['issued_left_g'][i]
            lots[name]=dict(unit=unit,issued=base/g,used=(base-rest)/g,remaining=rest/g)
        lots['naan']=dict(unit='count',issued=len(a['bread_xyz']),used=len(breads),remaining=len(a['bread_xyz'])-len(breads))
        if self.current:self.assist+=np.linalg.norm(s.rig.load[self.current[1]])
        return dict(values=v,lots=lots,served_ids=[rig['ids'][j+1] for j in servings],
             max_speed_m_s=max(np.linalg.norm(rig['v'][1:],axis=1).max(),np.linalg.norm(a['bread_vel'],axis=1).max()),
             min_support_N=min(min(rig['support_N'][1:]),min(a['support_N'][14:])),
             native=a,tools=s.rig.x,velocity=s.rig.v,substeps=self.rows)

    def surface(self):
        self.ready()
        s=self.state
        out={self.paths[i]:273.15+float(t) for i,t in enumerate(s.raw[:9])}
        out.update({self.paths[14+i]:273.15+float(s.crust[i]) for i in range(4)})
        out[self.scene.actor('pan')]=273.15+s.pan
        return out
    def publish(self):pass
    def listen(self):return self.mics.get(self.state,'wide')
    def release(self):self.plant=None
