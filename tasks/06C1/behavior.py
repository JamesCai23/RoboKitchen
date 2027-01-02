"""06C1 curry105. Private physical station. The mobile robot alone issues actuator targets."""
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
    root=Path(host.root)
    (root/'kit_runtime/tmp').mkdir(parents=True,exist_ok=True)
    os.environ['EN26_TRIAL_ROOT']=str(root)
    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_06C1_644'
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
        if host.task!='06C1':raise RuntimeError('wrong station')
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

    def _pos654(self,k):return self.state.p[k]
    def _target654(self,k,mid,off,rot):
        from scipy.spatial.transform import Rotation
        if k==self.code.K:
            th=Rotation.from_matrix(rot).as_rotvec()[2]
            self.state.angref=self._theta+th
            c,s=math.cos(th),math.sin(th)
            return mid+np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@off
        return mid+off

    def _pinch654(self,mid,pts,gap,axis):
        c=self.code;s=self.state
        # The elliptic handle in anatomy.knife. Require two opposed
        # contacts, including its upward rake and varying handle radius.
        m,n=math.cos(s.knife),math.sin(s.knife)
        local=(pts-s.p[c.K])@np.array([[m,-n,0.],[n,m,0.],[0.,0.,1.]])
        x,y,z=local.T
        radius=.008+.0015*np.sin(83*y)
        if min(y)>.051 and max(y)<.151 and x[0]*x[1]<0.:
            if np.max((x/radius)**2+((z-.036-.22*(y-.051))/.011)**2)<=1.:
                self._theta=s.knife
                return c.K,2.*min(radius)

    def _edge654(self,s,c):
        # Enumerate actual onion and meat seams under the 110 mm edge.
        cuts=[(c.ON[0]+i*c.OW,c.ON[1],0,c.ORAD)for i in range(-4,5)]
        cuts.extend((x,y,1,.036) for x,y in c.TH)
        cuts.extend((x+off,y,0,.036) for x,y in c.TH for off in (-.017,.017))
        for j,(x,y,axis,d) in enumerate(cuts):
            p=np.array([x,y,c.BOARD[2]])
            delta=s.p[c.K]-p
            if abs(delta[1-axis])<(.004 if axis else .020) and abs(delta[axis])<.003:
                if abs(math.sin(s.knife-(math.pi*.5 if axis else 0.)))<.022:
                    return j,p,axis,d
        return None


    def install(self):
        self.paths=['/World/Jet0','/World/Saute']
        self.speaker=self.load('capture').Mic()
        d=P.DriveAPI.Apply(self.host.stage.GetPrimAtPath('/World/Jet0/Link'),'angular')
        d.CreateTargetPositionAttr(0.)
        d.CreateTargetVelocityAttr(0.)
        d.CreateStiffnessAttr(.18)
        d.CreateDampingAttr(.003)
        d.CreateMaxForceAttr(.13)
        self.durations=[0,0,0,0,0.,0.]
        self.previous=None

    def attach(self):
        self._reset654()
        self.state=self.code.Batch()
        import inspect,textwrap,types
        raw=textwrap.dedent(inspect.getsource(self.code.Batch.step))
        # Expose the unaccelerated, gripped 240 Hz callback boundary.
        loop='    for sub in substeps:'
        if raw.count(loop)!=1:raise RuntimeError('step changed')
        raw=raw.replace(loop,loop+'\n        target,cut=self.arm654()')
        end='    if dry is not None:self.support.dry_steps(self,dry)'
        assert raw.count(end)==1
        raw=raw.replace(end,'        yield sub\n'+end)
        env=dict(vars(self.code))
        exec(compile(raw,self.code.__file__,'exec'),env)
        self._act654=types.MethodType(env['step'],self.state)
        self.state.arm654=self._knife654
        self.zero={'Jet0':self.host.read('Jet0')[1].copy()}

    def dial(self,name):
        r=self.host.read(name)[1]@self.zero[name].T
        return math.atan2(r[1,0],r[0,0])

    def passive(self,i,dt):self._react654()

    def _knife654(self):
        return self._goal654[None,:],self._edge654(self.state,self.code)
    def observe(self,i,dt):
        c=self.code
        s=self.state
        angle=self.dial('Jet0')
        if i==0:
            self._active654=None
            key,goal,rot=self._grip654()
            self.dropped=None
            if key is not None:
                self._goal654=goal
                self._active654=self._act654(np.array([key],np.int32),goal[None,:],
                     native=lambda gas:min(1.,abs(math.degrees(angle))*.01))
        if self._active654 is not None:
            if i and self.held is not None:
                _,q,_=self._grip654()
                if q is not None:self._goal654=q
            if next(self._active654)!=i:raise RuntimeError('material substep')
            if i==11:
                if next(self._active654,None) is not None:raise RuntimeError('step overflow')
            self._load=s.f[c.K].copy()
        elif i==self.steps_per_tick-1:
            # The servo receives no scripted gas reference. The original
            # material integrator uses the post-contact joint angle only.
            s.step(np.empty(0,np.int32),np.empty((0,3)),
                   native=lambda gas: min(1.,abs(math.degrees(angle))*.01))
            if s.stepno!=self.tick+1:raise RuntimeError('material clock')
        return dict(angle_rad=angle)

    def project(self):
        s=self.state
        c=self.code
        t=self.tick
        bodies=np.r_[:18,c.R:c.L+2]
        r=dict(knife_xyz=s.p[c.K].copy(),yaw=s.knife,cutload_N=s.cutload,retained_g=s.left.copy(),cut_m=s.depth.copy(),force_cut_J=s.cut.copy(),heater_J=s.delivered,
               temperature_onion=s.onT,pan_C=s.pan,core_C=s.core,coat=s.adhere,balance_g=s.balance(),thermal_s=s.elapsed,
               hot=s.hot,stir_J=s.shear,bulk_C=s.sauce,steam=s.vap.copy(),loss_g=s.lost,coagulation=s.set,
               positions_m=s.p[bodies],side_kg=s.m[c.R:c.L+2],normal_N=s.support.normal,
               normal_by_body_N=s.normal[bodies],plates_g=s.plated,stock_g=s.stock,load_N=np.linalg.norm(s.f,axis=1).sum(),
               speed=np.linalg.norm(s.v,axis=1).max(),plate_v=s.support.speed)
        if not t:self.origin=dict(raw_g=c.CM.copy(),stock_g=s.stock.copy(),side_kg=r['side_kg'].copy())
        origin=self.origin
        prior=self.previous
        onion,aromatics,meat,simmer,yogurt,reduction=self.durations
        c=r["retained_g"]
        cuts=r["cut_m"]
        val={}
        measured=dict(max_cut_m=max(cuts),central_onion_cut_m=cuts[4],min_core_C=min(r["core_C"]),
                 coating_min=min(r["coat"]),abs_residual_g=abs(r["balance_g"]),thermal_s=r["thermal_s"])
        row=dict(tick=t,values=val,measured=measured)


        if abs(r["balance_g"])>1e-5:raise ValueError("Ingredient residual")
        ids=[j for j in range(3) if all(cuts[n]>.0354 and r["force_cut_J"][n]>.05 for n in (9+j,12+2*j,13+2*j))]
        used=[j for j in range(3) if min(r["coagulation"][6*j:6*j+6])>0]
        if not t:
            val.update(raw_thighs=sum(max(cuts[n] for n in (9+j,12+2*j,13+2*j))==0 and max(r["coagulation"][6*j:6*j+6])==0 for j in range(3)),
                       cooked_chicken_g=math.fsum(q*x for q,x in zip(origin["raw_g"],r["coagulation"])),mixed_sauce_ml=math.fsum(c))
        else:
            # Durations measured on the control clock only. The physical
            # simmer has five thermal substeps per control and no lid in this scene.
            hot=c[0]>0 and r["pan_C"]>r["temperature_onion"] and r["heater_J"]>prior["heater_J"]
            onion+=int(hot and c[13]>0 and c[2]==0)
            aromatics+=int(hot and min(c[2:4])>0 and not any(r["hot"]))
            meat+=int(all(r["hot"]) and r["pan_C"]>114 and c[4]==0)
            if c[7]>0:yogurt+=r["stir_J"]-prior["stir_J"]
            if min(c[5:7])>0 and r["bulk_C"]>=96 and c[7]==0 and all(r["hot"]):
                simmer+=1
                reduction+=math.fsum(r["steam"])-math.fsum(prior["steam"])
        mass=[q-loss for q,loss in zip(origin["raw_g"],r["loss_g"])]
        # Original core-temperature plus coagulation condition, per independent piece.
        uncooked=math.fsum(q for q,core,x in zip(mass,r["core_C"],r["coagulation"]) if core<75 or x<=.93)
        served,rice,lime,wedges,garnish=_seats(r)
        val.update(onion_fry_s=onion/20,aromatics_s=aromatics/20,cut_thighs=len(ids),
               coated_meat_g=math.fsum(m for m,x in zip(mass,r["coat"]) if x>0),
               meat_fry_s=meat/20,uncovered_simmer_s=simmer/20,reduction_g=reduction,
               raw_chicken_g=uncooked,plates_with_rice_and_chicken=len(served),yogurt_stir_J=yogurt,
               garnish_g=garnish,lime_on_side_g=lime,servings_plated=len(served),thighs_used=len(used))
        lots={}
        for name,(u,scale,indices) in DOSE.items():
            lots[name]=_lot(sum(origin["stock_g"][j] for j in indices)/scale,sum(r["stock_g"][j] for j in indices)/scale,u)
        lots["chicken thigh"]=_lot(len(origin["raw_g"])//6,(len(origin["raw_g"])//6)-len(ids),"count")
        portions=math.fsum(origin["side_kg"][:2])*1000
        lots["cooked basmati rice"]=_lot(portions,portions-rice,"g")
        lots["lime wedge"]=_lot(len(origin["side_kg"][2:]),len(origin["side_kg"][2:])-wedges,"count")
        lots["onion"]=_lot(.5,.5*(1-sum(cuts[n]>.0344 and r["force_cut_J"][n]>.05 for n in range(9))/9),"count")
        row.update(lots=lots,served_ids=served,min_support_N=min(r["normal_N"]),assist_N=r["load_N"],
                   max_speed_m_s=max(r["speed"],*map(abs,r["plate_v"])))
        self.previous=r
        self.durations=onion,aromatics,meat,simmer,yogurt,reduction
        self.assist+=r['load_N']
        row.update(native=r,jet=self.rows,dial=s.dial,
                   finger_m=[self.host.read("robot_"+side+"_link"+j)[0] for side in ("fl","fr") for j in ("7","8")])
        return row

    def surface(self):
        self.ready()
        s=self.state
        T={'/World/Saute':273.15+s.pan,'/World/Curry/HalfBulb':273.15+s.onT}
        T.update({'/World/Curry/WholeThigh%d'%i:273.15+np.mean(s.top[6*i:6*i+6]) for i in range(3)})
        T.update({'/World/Curry/Lot%d_%s'%(i,spec[0]):273.15+spec[3] for i,spec in enumerate(self.code.SPEC)})
        return T
    def publish(self):publish654(self)
    def listen(self):return self.speaker.tick(self.state)
    def release(self):self.speaker=None


# Frozen 638 physical reductions only, operating on in-memory solver state.
DOSE={"sunflower oil":("tbsp",13.8,[0]),"salt":("g",1,[1,10]),"garlic clove":("count",4.8,[2]),
      "ginger":("g",1,[3]),"tikka paste":("tbsp",16.5,[4]),"chopped tomatoes":("g",1,[5]),
      "water":("ml",1,[6]),"greek yogurt":("g",1,[7]),"ground almond":("g",1,[8]),"coriander":("g",1,[9,11,12])}
PLATES=((1.,-1.297,.942),(1.,-1.618,.942))


def _lot(initial,left,unit):
    if not -1.e-6<=left<=initial+1e-6:raise ValueError("Dose balance")
    remaining=max(0.,min(initial,left))
    return dict(unit=unit,issued=initial,remaining=remaining,used=initial-remaining)


def _seats(r):
    """The two physical plates own the landed food, not the cutting indices."""
    p=r["positions_m"]
    if len(p)!=22 or len(r["side_kg"])!=4 or len(r["normal_N"])!=len(PLATES):
        raise ValueError("incomplete chicken, side or plate readings")
    if not all(len(q)==3 and all(map(math.isfinite,q)) for q in p):
        raise ValueError("invalid service geometry")
    groups=[[] for _ in PLATES]
    for i,q in enumerate(p):
        # Existing chicken/side capture radii and seat-height tolerance.
        owners=[j for j,pos in enumerate(PLATES)
                if math.dist(q[:2],pos[:2])<(.106 if i<18 else .105)
                and abs(q[2]-pos[2])<.0005]
        if len(owners)>1:raise ValueError("ambiguous plate")
        if not owners:continue
        j=owners[0]
        if r["normal_N"][j]<=0:continue
        if "normal_by_body_N" in r and r["normal_by_body_N"][i]<=0:continue
        if i>=18 and r["side_kg"][i-18]<=0:continue
        groups[j].append(i)
    landed={i for group in groups for i in group}
    rice=1000*math.fsum(r["side_kg"][i-18] for i in (18,19) if i in landed)
    wedges=[i for i in (20,21) if i in landed]
    lime=1000*math.fsum(r["side_kg"][i-18] for i in wedges)
    served=[];garnish=0.
    if all(i in landed for i in range(18)):
        for j,g in enumerate(groups):
            if any(i<18 for i in g) and any(18<=i<20 for i in g) and any(i>=20 for i in g):
                served.append("plate"+str(j)+"/"+",".join(map(str,g)))
                garnish+=math.fsum(r["plates_g"][j][11:13])
    return served,rice,lime,len(wedges),garnish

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
    for name in ('Edge','KnifeWalnut'):
        offset('/World/Curry/'+name,s.p[a.code.K],s.knife)
