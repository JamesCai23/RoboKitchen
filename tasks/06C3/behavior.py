"""06C3 braise105. Private physical station. The mobile robot alone issues actuator targets."""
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
    import subprocess, os
    scratch=Path(host.root)/'native_runtime'
    scratch.mkdir(exist_ok=True)
    for f in task.glob('*.py'):shutil.copyfile(f,scratch/f.name)
    shutil.copyfile(payload/'amounts.json',scratch.parent/'amounts.json')
    for source,dest in [('bed.cpp','bed.so')]:
        subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O3',str(task/source),'-o',str(scratch/dest)],
                       check=True,cwd=scratch,env=dict(os.environ,TMPDIR=str(scratch)))
    task=scratch
    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_06C3_644'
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
    steps_per_tick=6

    def __init__(self,host):
        self.host=host
        if host.task!='06C3':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('stew')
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

    def _pos654(self,i):
        s=self.state
        p=s.p[i]
        return p[1:4]+s.b[int(p[0]),:3] if p[0]>=0 else p[1:4]
    def _target654(self,k,mid,off,rot):return mid+off
    def _pinch654(self,mid,pts,gap,axis):
        s=self.state
        candidates=[]
        for i in np.flatnonzero((s.kind==0)&(s.p[:,0]>=0)):
            p=s.p[i]
            loc=self._pos654(i)
            x=pts-loc
            r=p[7]
            if max(np.linalg.norm(x,axis=1))>r or np.prod(x@axis)>=0.:continue
            f=min(5.,max(0.,2*r-gap)*1070.)
            if .7*f<.001*p[10]*9.81:continue
            candidates.append((np.linalg.norm(mid-loc),int(i),2*r))
        if candidates:
            _,i,width=min(candidates)
            p=s.p[i]
            p[1:4]+=s.b[int(p[0]),:3]
            p[0]=-2
            return i,width
    def _jaw654(self,s,h):
        # Actual driven ALOHA finger centres substitute for the tong jaws.
        # Keep the same friction cap and load-dependent release. The piece
        # follows a bounded wrench. Gravity and wall contact resume on slip.
        i,goal,_=self._grip654()
        if i is not None:
            v=s.p[i]
            m=v[10]*.001
            cap=.7*min(5.,max(0.,2*v[7]-self._sample['gap_m'])*1070.)
            force=m*(950.*(goal-v[1:4])-57.*v[4:7]+[0.,0.,9.81])
            force*=min(1.,cap/max(1.e-12,np.linalg.norm(force)))
            if cap<m*9.81:
                self.dropped=i
                self.held=None
            else:
                self._load=force
                v[4:7]+=h*(force/m-[0.,0.,9.81])
                v[1:4]+=h*v[4:7]
                s.contact=max(s.contact,cap/.7)
                s.work+=h*abs(force@v[4:7])
        if self.dropped is not None:
            p=s.p[self.dropped]
            p[0]=-1
            self.dropped=None
        # The selected solver takes one receiving vessel. Recompute it from
        # the freely flying piece, then let grains() decide actual capture.
        if (s.p[:,0]==-1).any():
            p=s.p[np.flatnonzero(s.p[:,0]==-1)[0]]
            # Nearest interior wall. A miss raises the native spill signal.
            vessels=[j for j in range(23) if p[3]>=s.b[j,2]]
            s.target=min(vessels,key=lambda j:np.linalg.norm(s.b[j,:2]-p[1:3])-s.b[j,3])


    def install(self):
        self.names=['Jet0','Jet1']
        self.paths=['/World/'+n for n in self.names]+['/World/Bridge%d'%i for i in range(6)]
        self.mic=self.load('sensors').Microphone()
        self.prev=None
        self.total=0,0,0,0,0.,0.

    def attach(self):
        self._reset654()
        from types import SimpleNamespace
        import omni.physics.tensors as tensors
        h=self.host
        self.zero={n:h.read(n)[1].copy() for n in self.names}
        self.view=tensors.create_simulation_view('numpy',h.sid)
        self.all=self.view.create_rigid_body_view('/World/Bridge*')
        self.idx=np.array([list(self.all.prim_paths).index(n) for n in self.paths[2:]],np.uint32)
        self.force=np.zeros((6,3),'f')
        self.torque=self.force.copy()
        self.state=self.code.World(SimpleNamespace(out=h.root),'station',None)
        s=self.state
        self._touch654=s.contact_step
        def grains(h,recv):
            self._jaw654(s,h)
            self._force654+=self._load/12.
            return self._touch654(h,s.target)
        s.contact_step=grains
        self.basis={k:(v['issued'],v['unit'],v['total_g']) for k,v in self.load('amount').lots.items()}

    def dial(self,name):
        r=self.host.read(name)[1]@self.zero[name].T
        return math.atan2(r[1,0],r[0,0])


    def passive(self,i,dt):
        self._react654()
        # Native scale_step with the common stage advancing once per 1/120 s.
        s=self.state
        p=self.all.get_transforms()
        v=self.all.get_velocities()
        dz=p[self.idx,2]-self.code.HOME[:6,2]
        self.spring=np.clip(-31500*dz-535*v[self.idx,2],-120.,160.)
        self.force[self.idx,2]=self.spring+5.*9.81-s.loads[:6]-s.b[:6,11]*20
        self.all.apply_forces_and_torques_at_position(self.force,self.torque,np.ascontiguousarray(p[:,:3]),self.idx,True)

    def observe(self,i,dt):
        s=self.state
        ang=np.array([self.dial(n) for n in self.names])
        s.dz[:6]=self.all.get_transforms()[self.idx,2]-self.code.HOME[:6,2]
        if np.max(np.abs(s.dz))>.012:raise RuntimeError('unstable scales')
        if i==self.steps_per_tick-1:
            # Degree of actual opening maps continuously to the installed
            # heater powers. No autonomous sequence or reference controls.
            pan,pot=np.clip(ang/np.radians(100.),0.,1.)
            s.t.watt,s.t.tpan=2850*pan,21.+173.*pan
            s.t.boiler,s.t.tpot=2250*pot,21.+94.*pot
            self._force654=np.zeros(3)
            s.tick_once()
            self._load=self._force654.copy()
            if s.tick!=self.tick+1:raise RuntimeError('material clock')
        return dict(angle_rad=ang,dz=s.dz[:6].copy(),spring_N=self.spring.copy())

    def project(self):
        s=self.state
        t=s.t
        p=s.p
        beef=p[s.kind==0]
        roots=p[(s.kind==4)|(s.kind==5)]
        def plate(j):
            roots=p[(p[:,0]==j)&((s.kind==4)|(s.kind==5))&(p[:,20]>0)]
            above=[m[10] for m in p[s.inside(j,0)] if any(m[3]>root[3] and math.dist(m[1:3],root[1:3])<root[7]+m[7] for root in roots)]
            return dict(g=[s.mass(j,a) for a in range(10)],mash_g=roots[:,20]@roots[:,10],beef_above_g=sum(above),
                        sauce_g=s.film[j].sum()+s.liq[j].sum()+p[s.inside(j),31].sum())
        raw=[sum(s.mass(a,k) for a in seq) for k,seq in enumerate(((6,7,8),(10,),(11,),(12,),(13,),(14,),(15,),(16,),(17,),(18,)))]
        r=dict(beef_body=beef[:,0:11].copy(),beef_charge_N=s.loads[:2].copy(),body_scale_N=self.spring.copy() if s.tick else None,tick=s.tick,sec=s.sec,residual_g=s.residual(),issued=self.basis,
               raw_solid_g=raw,raw_dishes_g=s.liq[19:23,:4].diagonal().tolist(),
               water_g=t.water,pan_g=[s.mass(0,k) for k in range(10)],pan_C=t.pan,roots_g=[s.mass(1,k) for k in range(10)],
               sw=t.sw,sp=t.sp,covered=t.covered,sear=beef[:,17:19].copy(),beef_g=beef[:,10].copy(),soft=beef[:,19],
               press_contact_N=s.contact if s.drive==self.code.PRESS else None,drive_work_J=s.work,evap=t.evap,
               plates=[plate(j) for j in range(2,6)],quarters_g=p[(s.kind==1)&(p[:,26]==0),10].sum(),
               onion_soft_g=p[(s.kind==2)&(p[:,19]>.77),10].sum(),drain_g=s.drain,mash_g=roots[:,10]@roots[:,20],
               forces=s.applied,loads=s.loads[2:6],velocity_max=np.linalg.norm(p[:,4:7],axis=1).max(),
               plate_v=self.all.get_velocities()[self.idx[2:],:3],heater_J=t.heat1,pot_J=t.heat2)
        prev=self.prev
        i=s.tick
        herb,parallel,swede,combined,press,reduced=self.total
        if i:initial,residual,basis=self.history
        if r["tick"]!=i or abs(r["sec"]*20-i)>1.e-4:raise ValueError("Control-clock gap")
        if abs(r["residual_g"])>1e-4:raise ValueError("Mass residual")
        if i==0:

            basis=r["issued"]
            residual=dict(zip(RAW,r["raw_solid_g"]+r["raw_dishes_g"]))
            # Mash water is in its vessel on reset; count deployment on actual root immersion.
            residual["mash_water"]=r["water_g"]
            initial=residual.copy()
        pan=r["pan_g"]
        if prev:
            ds=r["sw"]-prev["sw"];dp=r["sp"]-prev["sp"]
            swede+=int(ds>0 and r["roots_g"][5]==0)
            combined+=int(ds>0 and dp>0)
            parallel+=int(dp>0 and pan[0]>0 and (r["covered"]>prev["covered"] or max(r["sear"][0])>0))
            herb+=int(min(pan[1],pan[7],pan[9])>0 and pan[2]==0 and r["pan_C"]>100)
            if r["press_contact_N"] and r["press_contact_N"]>0:
                press+=r["drive_work_J"]-prev["drive_work_J"]
            if r["covered"]>prev["covered"]:
                reduced+=r["evap"]-prev["evap"]
        d=r["plates"]
        served=["dish"+str(j) for j,y in enumerate(d,1) if y["mash_g"]>0 and y["g"][0]>0 and y["sauce_g"]>0 and y["g"][6]>0]
        seared=math.fsum(m for m,a in zip(r["beef_g"],r["sear"]) if min(a)>0)
        v=dict(overlap_mash_beef_s=parallel/20,seared_beef_g=seared,
               quartered_mushroom_g=r["quarters_g"],herb_mushroom_s=herb/20,
               soft_onion_g=r["onion_soft_g"],covered_beef_s=r["covered"],
               tender_meat_g=math.fsum(m for m,x in zip(r["beef_g"],r["soft"]) if x>.77),
               gravy_reduction_g=reduced,swede_alone_s=swede/20,combined_boil_s=combined/20,
               drain_ml=r["drain_g"],mash_work_J=press,servings=len(served),
               # Conservative projected overlap. Count only pieces above at least
               # one macerated root with intersecting horizontal footprints.
               beef_on_mash_g=math.fsum(y["beef_above_g"] for y in d),
               gravy_on_mash_g=math.fsum(y["sauce_g"] for y in d if y["mash_g"]>0),
               broccoli_on_plate_g=math.fsum(y["g"][6] for y in d))
        if not i:v.update(browned_beef_g=math.fsum(m for m,a in zip(r["beef_g"],r["sear"]) if max(a)>0),mashed_roots_g=r["mash_g"])
        lots={}
        for name,g in zip(RAW,r["raw_solid_g"]+r["raw_dishes_g"]):
            # Bay leaves return to the source after braising. Preserve the observed
            # maximal withdrawal, not the mass lost to heat during use.
            residual[name]=min(g,residual[name])
        if min(r["water_g"],r["roots_g"][4]+r["roots_g"][5])>0:residual["mash_water"]=initial["mash_water"]-basis["mash_water"][2]
        for name,(q,u,g) in basis.items():
            if abs(initial[name]-g)>1e-4:raise ValueError("Unbound lot "+name)
            left=q*max(0,min(1,residual[name]/initial[name]))
            lots[name.replace("_"," ")]=dict(unit=u,issued=q,used=q-left,remaining=left)
        row=dict(tick=i,values=v,served_ids=served,lots=lots,
                   assist_N=math.hypot(*r["forces"][:3]),min_support_N=min(r["loads"]),
                   max_speed_m_s=max(r["velocity_max"],max(math.hypot(*a)for a in r["plate_v"])),
                   measured=dict(bay_in_pan_g=pan[7],min_beef_overlap_per_plate_g=min(y["beef_above_g"] for y in d),
                                 min_beef_g=min(y["g"][0]for y in d),min_mash_g=min(y["mash_g"] for y in d),
                                 min_gravy_g=min(y["sauce_g"] for y in d),max_abs_error_g=abs(r["residual_g"])))

        self.prev=r
        self.total=herb,parallel,swede,combined,press,reduced
        self.history=initial,residual,basis
        self.assist+=row['assist_N']+np.linalg.norm(self._load)
        row.update(native=r,substeps=self.rows,finger_m=[self.host.read('robot_fl_link8')[0]])
        return row

    def surface(self):
        self.ready()
        t=self.state.t
        return {'/World/Cook/iron':273.15+t.pan,'/World/Cook/steel':273.15+t.pot,
                '/World/Cook/glass':273.15+t.glass,'/World/Cook/water':273.15+t.waterT}
    def publish(self):publish654(self)
    def listen(self):return self.mic.capture(self.state)
    def release(self):
        self.state.log.close()
        self.state.contacts.close()
        self.all=self.view=None

# Frozen 638 projection for the live material sensors.
RAW=("diced_beef","chestnut_mushroom","red_onion","carrot","swede","potato","broccoli","bay_leaf","garlic_clove","thyme",
     "rapeseed_oil","tomato_puree","vegetable_stock","black_pepper")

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
    # Original init combines all tissue. Reuse the native deformer and
    # require exact placement agreement before updating a contiguous slice.
    g=geom('/World/Cook/tissue')
    if not ctx:
        ctx['maker']=a.load('surface').Maker()
        ctx['v']=np.array(g.GetPointsAttr().Get())
        ctx['c']=np.array(g.GetDisplayColorAttr().Get())
    maker=ctx['maker']
    maker.food(s,0.,None)
    v=maker.outputs['tissue_food_0'][0]
    if 'cut' not in ctx:
        x=ctx['v']
        start=next((int(j) for j in np.flatnonzero(np.max(abs(x-v[0,:3]),axis=1)<1.e-5)
              if j+len(v)<=len(x) and np.allclose(x[j:j+len(v)],v[:,:3],atol=1.e-5,rtol=0.)),None)
        if start is None:raise RuntimeError('braise reset layout differs')
        ctx['cut']=slice(start,start+len(v))
    sl=ctx['cut']
    if not np.array_equal(ctx['v'][sl],v[:,:3]):
        ctx['v'][sl]=v[:,:3]
        write(g,ctx['v'])
    if not np.array_equal(ctx['c'][sl],v[:,3:6]):
        ctx['c'][sl]=v[:,3:6]
        g.GetDisplayColorAttr().Set(Vt.Vec3fArray.FromNumpy(ctx['c']))
