"""06C2 tarts109. Private physical station. The mobile robot alone issues actuator targets."""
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
        ns='_en26_06C2_644'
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
        if host.task!='06C2':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('batch')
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
        pkt.update(grasp=self._sample,load_N=self._load.copy())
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

    def _reset654(self):
        self.held=None
        self.dropped=None
        self._load=np.zeros(3)
        self._pair=()
        self._sample=None

    def _react654(self):
        import carb
        if not self._pair or self.held is None:return
        for name,p in self._pair:
            self.host.sim.apply_force_at_pos(self.host.sid,PS.sdfPathToInt('/World/'+name),
                carb.Float3(*map(float,-self._load*.5)),carb.Float3(*map(float,p)),'Force')

    def _grip654(self):
        self._sample=None
        self._load=np.zeros(3)
        self._pair=()
        if self.dropped is not None:return None,None,None
        for side in ('fr','fl'):
            if self.held and self.held[0]!=side:continue
            names=['robot_'+side+'_link'+j for j in ('7','8')]
            (u,R),(v,S)=[self.host.read(n) for n in names]
            a=u+.000985*R[:,1]
            b=v-.000985*S[:,1]
            axis=R[:,2]-S[:,2]
            axis/=np.linalg.norm(axis)
            mid=(a+b)*.5
            gap=(b-a)@axis
            pts=np.array([a,b])
            if self.held is None:
                if gap<=0. or gap>.079:continue
                obj=self._pinch654(mid,pts,gap,axis)
                if not obj:continue
                k,width=obj
                self.held=(side,k,width,R.copy(),self._pos654(k)-mid)
            _,k,width,rest,off=self.held
            rot=R@rest.T
            target=self._target654(k,mid,off,rot)
            error=np.linalg.norm(target-self._pos654(k))
            if gap>width+.0015 or gap<=0. or error>.046:
                self.dropped=k
                self.held=None
                return None,None,None
            self._pair=tuple(zip(names,pts))
            self._sample=dict(key=k,side=side,points_m=pts,gap_m=gap,goal_m=target,error_m=error)
            return k,target,rot
        return None,None,None

    def _pos654(self,k):return self.state.tools[k].p
    def _target654(self,k,mid,off,rot):return mid+off
    def _pinch654(self,mid,pts,gap,axis):
        q=pts-self.state.tools["palm"].p
        # surface.tools6 PadBridge, 35 x 14 x 10 mm atop the four pads.
        if (np.max(abs(q-[0.,0.,.035]),axis=0)<=[.0175,.007,.005]).all() and q[0,0]*q[1,0]<0.:
            return "palm",.035

    def _rub654(self):
        c=self.code
        b=self.state
        key,target,_=self._grip654()
        if key is None and not self.dropped:return
        p=b.tools['palm']
        body=b.tools['mix']
        x=p.p-body.p
        r,height=c.size('mix')
        radius=np.linalg.norm(x[:2])
        inside=radius<r-.010
        lip=abs(radius-r)<.009
        floor=max(c.Z,body.p[2]+height if lip else (body.p[2]+c.poolheight('mix',b.mix)-.016 if inside else c.Z))
        mass=(p.tare+b.load('palm'))*.001
        p.impact=0.
        v0=p.v.copy()
        p.substep(target,0.,floor,mass,key is not None,0.)
        if key is not None:
            self._load=mass*(p.v-v0)/c.H
            self._load[2]+=mass*c.G-p.N
        if self.dropped and p.N>0. and np.linalg.norm(p.v)<1.e-4:
            self.dropped=None
            p.off()
        self._impulse+=p.impact
        if p.N>0.:
            self._noise+=p.N*np.linalg.norm(p.v)/12.
        # The original palm contact law. Neither a grip by itself nor
        # a point crossing the rim creates work. Require native support.
        if p.N>0. and inside and np.linalg.norm(p.p[:2]-body.p[:2])<r-.010:
            energy=p.N*(p.slip+.004)*c.H
            b.crumb=1.-(1.-b.crumb)*math.exp(-2.65*energy)
            b.heat.chill[0]+=energy*.011
            self._energy+=energy
            self._press=p.N
    def _sound654(self):
        b=self.state
        p=b.tools['palm']
        b.source=p.p.copy()
        b.drive[0]+=self._impulse
        b.drive[1]+=self._noise
        b.motion=dict(actor='palm',p=p.p,v=p.v,angle=p.a,f=p.F,N=p.N,torque_Nm=p.torque,
            held=p.grip,contact_work_J=p.work,limit_N=p.limit)


    def install(self):
        self.names=['Roaster','Thermostat']
        self.paths=['/World/'+n for n in self.names]
        drive=P.DriveAPI.Apply(self.host.stage.GetPrimAtPath('/World/Roaster/Link'),'angular')
        drive.CreateTypeAttr('force')
        drive.CreateTargetPositionAttr(0.)
        drive.CreateTargetVelocityAttr(0.)
        drive.CreateStiffnessAttr(298.)
        drive.CreateDampingAttr(28.)
        drive.CreateMaxForceAttr(56.)
        # The thermal dial is free to turn under measured contacts only.
        self.high=None
        self.cool=[]
    def attach(self):
        self._reset654()
        self._energy=0.
        self.zero={n:self.host.read(n)[1].copy() for n in self.names}
        self.state=self.code.Batch(self,case='station',validation=False)

    def read_dials(self):
        from scipy.spatial.transform import Rotation
        return {n:float(np.linalg.norm(Rotation.from_matrix(
                    self.host.read(n)[1]@r.T).as_rotvec())) for n,r in self.zero.items()}

    def passive(self,i,dt):self._react654()
    def publish(self):publish654(self)
    def release(self):self.mic=None

    def begin(self,b,work):return None
    def advance(self,b):
        d=self.read_dials()
        b.door,b.dial=map(math.degrees,(d[n] for n in self.names))
    def finish(self,b,pcm):self.block=pcm

    def observe(self,i,dt):
        if not i:self._noise=self._impulse=0.
        self._press=0.
        self._rub654()
        a=self.state
        if i==11:a.tick_once(work=self._sound654 if self.held or self.dropped or self._impulse else None)
        p=a.tools['palm']
        return dict(**self.read_dials(),p_m=p.p.copy(),load_N=self._load.copy(),normal_N=self._press,slip_m_s=p.slip if hasattr(p,'slip') else 0.,energy_J=self._energy)

    def project(self):
        s=self.state
        h=s.heat
        if abs(s.balance())>1.e-5:raise RuntimeError('ingredients')
        pies=s.pies
        if self.high is None:self.high=h.T[2].copy()
        self.high=np.maximum(self.high,h.T[2])
        if all(p.slot=='tin' for p in pies):self.cool.append(min(self.high-h.T[2]))
        parts=[b for p in pies for b in (p.piece,p.half) if b is not None]
        served=[str(p.i) for p in pies if p.slot in ('plate','rack') and p.mass()>0 and p.piece]
        golden=np.pi*35**2*(h.brown[2]>0)*[p.lid>0 for p in pies]
        v=dict(formed_pies=sum(p.shell>0 and p.lid>0 for p in pies),filled_wells=sum(p.shell>0 and p.fruit>0 for p in pies),
               empty_wells=sum(p.shell==0 and p.fruit==0 for p in pies),pastry_fold_J=s.folds,chill_s=h.chilltime,
               fruit_filling_g=s.fruit*s.blend,glaze_reserved_g=s.stock['glazing_egg'],
               glazed_seals=sum(p.edge>0 and p.glaze>0 and p.seal>=.99 for p in pies),vent_cuts=sum(p.vent>=.99 and p.ventwork>0 for p in pies),
               bake_s=h.bake,rolled_mm=max(p.thick*1000 for p in pies),finished_pies=len(served),
               icing_on_pies_g=sum(p.snow for p in pies),filling_left_g=s.fruit,
               rubbed_crumb_g=s.crumb*(s.issue['plain_flour']+s.issue['unsalted_butter']),
               min_golden_area_mm2=min(golden),cooling_before_release_K=sum(self.cool[-1:]))
        lots=_balances(dict(bin_g=s.stock,blend=s.blend,fruit_g=s.fruit,crumb=s.crumb),s.issue)
        self.assist+=sum(np.linalg.norm(q['load_N']) for q in self.rows)/12.
        loads=[p.normal for p in parts]
        return dict(values=v,lots=lots,served_ids=served,min_support_N=sum(loads) if not loads else min(loads),
                    max_speed_m_s=max(np.linalg.norm(p.v) for p in parts+[s.tin]),native=h.summary(),
                    crumb=s.crumb,energy_J=self._energy,palm_m=s.tools['palm'].p,substeps=self.rows,finger_m=[self.host.read('robot_fl_link'+j)[0] for j in ('7','8')],door=s.door,dial=s.dial)
    def surface(self):
        self.ready()
        return {'/World/Bakery/Tin_metal':273.15+self.state.heat.metal,
                '/World/Bakery/ServicePlate_china':273.15+self.state.dish.T}
    def listen(self):return self.block


COUNT_G={"satsuma":111.5/1.5,"apple":117/.75,"lemon":3/.75,"egg":45/.75,"glazing_egg":45/.75}


def _balances(r,issue):
    lots={}
    for name,q in issue.items():
        if name in r["bin_g"]:remaining=r["bin_g"][name]
        elif name in ("plain_flour","unsalted_butter"):
            # The weighed dry mix is charged as a single batch before kneading.
            remaining=q if r["crumb"]==0 else q*(1-r["crumb"])
        elif name=="fruit_mincemeat":
            # It is a sublot of the blended filling. Reserve the corresponding
            # mass fraction still in the fruit bowl, never consume its surplus.
            fruited=math.fsum(issue[n]-r["bin_g"][n] for n in ("satsuma","apple","lemon"))
            remaining=min(q,q*r["fruit_g"]/(q+fruited)) if r["blend"]>0 else q
        else:raise ValueError("Unmapped lot "+name)
        scale=COUNT_G.get(name,1.)
        if not -1e-7<=remaining<=q+1e-7:raise ValueError("Imbalanced "+name)
        left=max(0.,min(q,remaining))
        lots[name.replace("_"," ")]=dict(unit="count" if name in COUNT_G else "g",issued=q/scale,
                                              used=(q-left)/scale,remaining=left/scale)
    return lots

from pxr import UsdGeom as G, Gf
def publish654(a):
    stage=a.host.stage
    s=a.state
    ctx=getattr(a,'_display654',None)
    if ctx is None:
        if a.tick!=0:raise RuntimeError('needs reset capture')
        ctx=a._display654={}
    def geom(name):
        obj=G.Mesh.Get(stage,name)
        if not obj:raise RuntimeError('unknown mesh '+name)
        return obj
    def offset(name,p,angle=0.):
        g=geom(name)
        if name not in ctx:
            ctx[name]=(g.AddTransformOp(opSuffix='station654'),p.copy(),angle)
        op,x,base=ctx[name]
        m=Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),np.degrees(float(angle-base))))
        m.SetTranslateOnly(Gf.Vec3d(*p)-m.TransformDir(Gf.Vec3d(*x)))
        op.Set(m)
    def write(g,v):
        v=np.ascontiguousarray(v,dtype='f')
        g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v))
        g.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack((v.min(0),v.max(0)))))
    for name in ('PressurePads_dry','PadBridge_dry'):
        offset('/World/Bakery/'+name,s.tools['palm'].p)
    if ctx.get('crumb')!=s.crumb:
        scene=a.load('surface')
        parts=scene.Scene()
        scene.vessels(parts,s,False)
        meshes=parts.out()
        for name in ('butter_dry','contents_mix_dry'):
            v,_,c,*_=meshes[name]
            g=geom('/World/Bakery/'+name)
            if len(v)!=len(g.GetPointsAttr().Get()):raise RuntimeError('bakery topology')
            write(g,v)
            g.GetDisplayColorAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(c,dtype='f')))
        ctx['crumb']=s.crumb
