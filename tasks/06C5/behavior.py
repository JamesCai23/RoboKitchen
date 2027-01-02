"""06C5 bread107. Private physical station. The mobile robot alone issues actuator targets."""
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
    import os
    os.environ['EN26_TRIAL_ROOT']=str(host.root)
    if True:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_06C5_644'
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
    steps_per_tick=10

    def __init__(self,host):
        self.host=host
        if host.task!='06C5':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('soda')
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
                self._shaft=R[:,1].copy()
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

    def _pos654(self,k):return self.state.drive[k].x
    def _target654(self,k,mid,off,rot):
        # Indexed cup guide. Rotation about the wrist controls the binary slide;
        # setting a gripper target near the mixing bowl has no effect on flow.
        from scipy.spatial.transform import Rotation
        self._twist=float(Rotation.from_matrix(rot).as_rotvec()@self._shaft)
        return mid+off

    def _pinch654(self,mid,pts,gap,axis):
        c=self.code
        for k,(_,_,r,rho,bore) in c.CUPS.items():
            if not bore:continue
            # Opposed finger surfaces inside the authored cup profile.
            q=pts-self._pos654(k)
            z=q[:,2]
            L=.018+.001*c.G[k]/(math.pi*r*r*rho)
            if min(z)<.002 or max(z)>L:continue
            rr=r+np.interp(z,[.002,L-.003,L],[.003,.004,.005])
            if np.all(np.linalg.norm(q[:,:2],axis=1)<=rr) and q[0,:2]@q[1,:2]<0.:
                return k,float(sum(rr))

    def _actuate654(self):
        self._twist=0.
        k,g,_=self._grip654()
        who=k or self.dropped or ''
        gate=bool(k and abs(self._twist)>=.42)
        return ('pour_'+k if gate else ('carry' if k else 'rest')),who,g

    def _bind654(self):
        # Retain original 200 Hz native drive, stream, deposit, sound, mass
        # and thermal computations, yielding only at the native substep boundary.
        import inspect,textwrap,types
        raw=textwrap.dedent(inspect.getsource(self.code.Batch.step))
        top='        d=self.drive.get(who)'
        end='    scale=300/(count*.05)'
        if raw.count(top)!=1 or raw.count(end)!=1:raise RuntimeError("bread drive changed")
        raw=raw.replace(top,'''        name,who,goal=self.arm654()
        self.active,self.stage=who,name
'''+top)
        old='        goal=None if not d else (route(u) if callable(route) else path(self.start,route,u))'
        if raw.count(old)!=1:raise RuntimeError("bread path changed")
        raw=raw.replace(old,'').replace(end,'        yield k\n'+end)
        env=dict(vars(self.code))
        exec(compile(raw,self.code.__file__,'exec'),env)
        self._act654=types.MethodType(env['step'],self.state)
        self.state.arm654=self._actuate654


    def install(self):
        self.names=['Roaster','Thermostat']
        self.paths=['/World/'+n for n in self.names]
        drive=P.DriveAPI.Apply(self.host.stage.GetPrimAtPath('/World/Roaster/Link'),'angular')
        drive.CreateTypeAttr('force')
        drive.CreateTargetPositionAttr(0.)
        drive.CreateTargetVelocityAttr(0.)
        drive.CreateStiffnessAttr(6.5)
        drive.CreateDampingAttr(.52)
        drive.CreateMaxForceAttr(49.)
        # The thermal dial is free to turn under measured contacts only.

        self.mic=self.load('sound').Sound()
        self.load('native').lib()
        self.taps=[]

    def attach(self):
        self._reset654()
        self.zero={n:self.host.read(n)[1].copy() for n in self.names}
        self.state=self.code.Batch(case='station',short=False)
        self.state.hinges=self.appliance
        self._bind654()

    def read_dials(self):
        from scipy.spatial.transform import Rotation
        return {n:float(np.linalg.norm(Rotation.from_matrix(
                    self.host.read(n)[1]@r.T).as_rotvec())) for n,r in self.zero.items()}

    def passive(self,i,dt):self._react654()
    def publish(self):publish654(self)
    def release(self):self.mic=None

    def appliance(self,*unused):
        d=self.read_dials()
        return tuple(math.degrees(d[n]) for n in self.names)

    def observe(self,i,dt):
        s=self.state
        if not i:self._active654=self._act654(('rest',1,'',None,0.,None),0,native=self.appliance)
        if next(self._active654)!=i:raise RuntimeError('bad soda substep')
        if i==9 and next(self._active654,None) is not None:raise RuntimeError('substep overflow')
        if any(q.startswith('spillage') for q in s.miss):
            raise RuntimeError('native spillage cannot be counted as in-bowl deposit')
        k=s.active
        if k:
            d=s.drive[k]
            self._load=d.f.copy()
            if self.dropped and d.support>0 and np.linalg.norm(d.v)<.0001:self.dropped=None
        return dict(**self.read_dials(),cup=k,twist_rad=self._twist,gate=s.stage.startswith("pour_"),
                    load_N=self._load.copy(),p_m=s.drive[k].x.copy() if k else None)

    def project(self):
        s=self.state
        lot=s.ledger()
        h=s.heat.report()
        food=[s.drive[k] for k in ('loaf','heel','plain','slice') if k in s.drive]
        ready=(len(food)==4 and all(np.linalg.norm(o.x[:2]-[1.802,.224])<.106 for o in food[2:])
               and all(np.linalg.norm(o.x[:2]-[2.106,.223])<.29 for o in food[:2]))
        if s.tap:self.taps.append(s.tap)
        solids=lot['loaf_net_g']
        v=dict(mixed_dough_g=solids*s.hyd,
          baked_loaves=int(solids>0 and min(s.heat.T[:,2])>=93 and min(s.heat.set[:,2])>.92),
          dusted_sheet_g=lot['sheet_residue_g']+s.adhere,rubbed_butter_g=lot['incorporated_or_deposited_g']['butter']*s.rub,
          knife_mix_J=sum(n for k,n in s.work.items() if k=='knife_mix'),
          loaf_diameter_cm=200*s.radius*int(s.ontray and solids>0),
          intersecting_scores=sum(int(min(q[24:57])>=.021) for q in s.groove),
          bake_s=s.heat.hot,base_tap_N=sum(t['impulse_Ns']/.005 for t in self.taps[-1:]),
          tap_resonance_Hz=sum(t['Hz'] for t in self.taps[-1:]),covered_rack_cool_s=s.heat.cool,
          cross_section_mm2=sum(a['area_m2']*1e6 for a in s.sections.values()),
          spread_butter_g=lot['in_pores_g']+lot['spread_g'],sliced_loaves=int(bool(s.cuts) and lot['heel_g']>0))
        if s.cuts:raise RuntimeError('cut food requires measured slice area')
        self.assist+=sum(np.linalg.norm(e['load_N']) for e in self.rows)/10.
        self.assist+=sum(np.linalg.norm(a.f) for a in food)
        return dict(values=v,lots=inventory(lot),served_ids=['loaf'] if ready else [],
          max_speed_m_s=max(np.linalg.norm(a.v) for a in food),min_support_N=min(a.support for a in food),
          lot=lot,native=h,substeps=self.rows,cups={n:s.drive[n].obs() for n in self.code.CUPS},miss=s.miss,finger_m=[self.host.read('robot_fl_link'+j)[0] for j in ('7','8')],door=s.oven_angle,dial=s.dial)

    def surface(self):
        self.ready()
        h=self.state.heat
        return {'/Soda/rack':273.15+h.rack,'/Soda/sheet':273.15+h.tray}
    def listen(self):return self.mic.block(self.state)


def inventory(lot):
    conv={"buttermilk":("ml",1.03),"bicarbonate":("tsp",4.6),"salt":("tsp",6.)}
    out={}
    for key,g in lot["issued_g"].items():
        unit,f=conv.get(key,("g",1.))
        left=lot["remaining_g"][key]
        if left<0 or left>g:raise ValueError("Invalid stock mass")
        out[key.replace("_"," ")]=dict(unit=unit,issued=g/f,remaining=left/f,used=(g-left)/f)
    if abs(lot["balance_error_g"])>1e-6:raise ValueError("Unbalanced flour, water or fat")
    return out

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
    for name,(_,_,r,rho,bore) in a.code.CUPS.items():
        if not bore:continue
        pos=s.drive[name].x
        path='/Soda/'+name
        offset(path+'_measure',pos)
        offset(path+'_gate',pos+[bore*2.1 if s.stage=='pour_'+name else 0.,0.,0.])
        offset(path,pos)
        g=geom(path)
        key=(name,'stock')
        if key not in ctx:ctx[key]=np.array(g.GetPointsAttr().Get())
        if not s.stock[name]:g.MakeInvisible()
        elif s.stock[name]!=a.code.G[name]:
            v=ctx[key].copy()
            v[:,2]=.924+(v[:,2]-.924)*s.stock[name]/a.code.G[name]
            write(g,v)
