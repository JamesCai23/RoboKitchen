"""04C2 cook111. Private physical station. The mobile robot alone issues actuator targets."""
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

def native(host):
    payload=Path(host.payload)

    task=payload/'task'

    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_04C2_644'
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
    steps_per_tick=5

    def __init__(self,host):
        self.host=host
        if host.task!='04C2':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('model')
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
        c=self.code
        self.ph=self.load('bench')
        self.paths=['/Kitchen/Board','/World/CasseroleLid','/World/Knob1']
        self.ph.prepare(self.host.stage)
        self.speaker=self.load('audio').Microphones()
        self.visual=self.load('surfaces').Gallery()
        self.mirror=self.load('stage').Mirror(self.host.stage)
        self.pair=set()
        self.excess=False
        self.jaws={}
        self.fork=0.
        self.cut=0.
        from scipy.spatial.transform import Rotation
        self.rotate=Rotation
        self.rot=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        self.origin=np.array(c.world([0,0,0]))

    def attach(self):
        h=self.host
        h.sim.simulate(.00001,0.)
        h.sim.fetch_results()
        def read(eng,name):
            x=eng.get_rigidbody_transformation(name)
            if not x.get('ret_val'):raise RuntimeError('missing board actor')
            return tuple(float(v) for k in ('position','rotation') for v in x[k])
        self.board=self.ph.Board(h.sim,h.sid,h.eng,read)
        self.state=s=self.code.Kitchen()
        self.issue=s.cup,s.powder
        self.zero=h.read('Knob1')[1]
        self.touch.take()
        h.hits.clear()

    def pads(self):
        # Inner faces of the original two distal ALOHA finger collision
        # boxes (21.999 x 7.970 mm in their individual link frames).
        for side in ('fl','fr'):
            names=['robot_'+side+'_link'+n for n in ('7','8')]
            (p,r),(q,s)=[self.host.read(n) for n in names]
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
        s=self.state
        current=self.host.read('Knob1')[1]
        ang=np.linalg.norm(self.rotate.from_matrix(current@self.zero.T).as_rotvec())
        cmd=dict(goals={},pitch={},yaw={},pull={},split={},gas=min(.49,.49*ang/math.radians(95)))
        self.react={}
        for who,names,x,U,gap,axis,points in self.pads():
            c=self.rot@(x-self.origin)
            if who not in self.jaws:
                for key,b in s.b.items():
                    if key in cmd['goals']:continue
                    r=(.021 if key in ('E0','E1') else .013 if key.startswith('B') else
                       .003 if key=='Mint' else .011)
                    direction=self.rot@axis
                    delta=c-b.p
                    if np.linalg.norm(delta)>r or not r<=gap<=2*r-2*abs(direction@delta):continue
                    self.jaws[who]=(key,U.T@(self.rot.T@(b.p-c)),U.copy(),b.angle,2*r)
                    break
            if who not in self.jaws:continue
            key,offset,Q,a,width=self.jaws[who]
            target=c+self.rot@U@offset
            if gap>width+.001 or gap<0 or np.linalg.norm(target-s.b[key].p)>.035:
                del self.jaws[who]
                continue
            rot=self.rotate.from_matrix(self.rot@U@Q.T@self.rot.T).as_rotvec()
            cmd['goals'][key]=(target,a+rot[1],.38)
            cmd['pitch'][key]=rot[0]
            cmd['yaw'][key]=rot[2]
            if key.startswith('E'):cmd['split'][key]=(width-gap)*920.
            if key.startswith('B') and 'p' in key:cmd['pull'][key]=(width-gap)*510.
            self.react[key]=(names,points)
        return cmd

    def passive(self,i,dt):
        s=self.state
        if not i:s.begin(self.command())
        self.board.pre(s,dt)
        if i:
            for r in s.forces:
                if abs(r[0]-(i-1)*dt)<1e-6 and r[1] in self.react:
                    self.force_on_jaws(*self.react[r[1]],-np.array(r[5:8]))

    def observe(self,i,dt):
        s=self.state
        r=self.board.post(s,dt)
        s.substep(dt)
        if i==4:s.end()
        return r

    def project(self):
        s=self.state
        r=s.state()
        if r['tick']!=self.tick:raise RuntimeError('material time drift')
        rings=[q['id'] for q in r['rounds'] if q['support']=='Pan' and q['m']>0]
        if len(rings)==2:self.pair.add(tuple(sorted(rings)))
        if len(rings)>2:self.excess=True
        self.fork+=sum(w[8] for w in s.contacts if w[1]=='Fork' and str(w[2]).startswith('B') and w[6]>0)
        self.cut+=sum(w[8] for w in s.contacts if w[1]=='Knife' and isinstance(w[2],int) and w[6]>0)
        peeled=sum(min(z)>=1 for z in s.front)
        used=sum(s.eggs==0)
        cakes=r['rounds']
        plate=[q for q in cakes if q['support']=='Plate']
        mint=r['bodies']['Mint']
        def overlap(a,b):
            d=math.dist(a['p'][:2],b['p'][:2])
            x,y=a['r'],b['r']
            if d>=x+y:return 0.
            if d<=abs(x-y):return math.pi*min(x,y)**2
            def area(u,w):
                t=math.acos(np.clip((d*d+u*u-w*w)/(2*d*u),-1.,1.))
                return u*u*(t-.5*math.sin(2*t))
            return area(x,y)+area(y,x)
        v=dict(unpeeled_bananas=sum(max(z)==0 for z in s.front),uncracked_eggs=sum(s.gaps==0),
            pancakes=len(cakes),bananas_used=peeled,eggs_used=used,peeled_bananas=peeled,
            fork_work_J=self.fork,centre_cut_work_J=self.cut,
            mixed_eggs=sum((sum(c['sources'][j] for c in cakes) if cakes else s.mix[j])>0 and s.dispersion>0 for j in (2,3)),
            retained_pulp_g=1000*(sum(s.mix[:2])+sum(s.scoop[:2])+sum(sum(q['sources'][:2]) for q in cakes)),
            two_piece_batches=len(self.pair) if not self.excess and len({j for p in self.pair for j in p})==2*len(self.pair) else 0,
            pancakes_turned=sum(min(x['exposure'])>0 and math.cos(x['theta'])<0 for x in cakes),
            min_face_brown_g=min((130*x['m']*(.78*a+.22*b) for x in cakes for a,b in x['brown']),default=0.),
            plated_pancakes=len(plate),overlap_area_mm2=1e6*sum(overlap(x,y) for i,x in enumerate(plate) for y in plate[:i]),
            sugar_on_stack_g=1000*r['sugar_layer']['kg'] if len(plate)==6 and r['sugar_layer'] else 0.,
            mint_g=1000*mint[8]*int(mint[-1]=='Plate' and any(math.dist(x['p'][:2],mint[:2])<x['r'] for x in plate)),
            lift_N=max((sum(a['tine_vertical_N']) for a in r['pickup'] or []
                   if a['locked'] and a['gap_m']>0 and a['load_N']<=1e-7),default=0.))
        lots={}
        for n,u,m,left in [('egg','count',len(s.eggs),len(s.eggs)-used),('banana','count',len(s.front),len(s.front)-peeled),
            ('vegetable oil','tbsp',self.issue[0]/.0138,s.cup/.0138),('icing sugar','g',self.issue[1]*1000,s.powder*1000),
            ('mint','sprig',mint[8]/.00048,mint[8]/.00048 if mint[-1]!='Plate' else 0.)]:
            lots[n]=dict(unit=u,issued=m,used=m-left,remaining=left)
        self.assist+=sum(math.hypot(*q[5:8]) for q in s.forces)
        speeds=[math.hypot(*q['vxy'],q['vz'])+q['r']*abs(q['angular_velocity']) for q in plate]
        forces=[q['m']*9.81 for q in plate if abs(q['vz'])<1.e-8]
        if plate and r['bite'] is not None:
            speeds.append(math.hypot(*r['bite'][3:6]))
            if len(forces)==len(plate):forces[-1]-=r['bite'][8]*9.81
        return dict(values=v,lots=lots,served_ids=['cake'+str(x['id']) for x in plate],
             min_support_N=min(forces) if forces and len(forces)==len(plate) else 0.,
             max_speed_m_s=max(speeds+[math.hypot(*mint[3:6])]),board=self.rows,
             body=r['bodies'],pan_C=s.pan,gas=s.gas,touch=s.contacts,applied=s.forces)

    def surface(self):
        self.ready()
        s=self.state
        temp={'/Kitchen/'+k:273.15+b.temp for k,b in s.b.items() if not k.startswith('E')}
        for i in range(2):
            for n in ('Left','Right','White','Yolk'):temp['/Kitchen/E%d%s'%(i,n)]=273.15+s.b['E'+str(i)].temp
        temp.update({'/Kitchen/Pan':273.15+s.pan,'/Kitchen/Plate':273.15+s.plate})
        return temp
    def publish(self):self.mirror.update(self.visual.dynamic(self.state))
    def listen(self):return self.speaker.sample(self.state)
    def release(self):self.board=None
