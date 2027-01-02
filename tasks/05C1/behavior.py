"""05C1 stew110. Private physical station. The mobile robot alone issues actuator targets."""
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

    if True:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_05C1_644'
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
        if host.task!='05C1':raise RuntimeError('wrong station')
        self.load=native(host)
        # Keep the selected CPU surface compiler, but never write its
        # output into the official task. Install before bulb imports kernel.
        src=Path(host.payload)/'task'/'kernel.py'
        text=src.read_text()
        old="src.parents[2]/'surface110.so'"
        if text.count(old)!=1:raise RuntimeError('unknown 110 kernel')
        module=ModuleType('kernel')
        module.__file__=str(src)
        text=text.replace(old,"Path("+repr(str(host.root)) + ")/'surface110.so'")
        if 'kernel' in sys.modules:raise RuntimeError('kernel namespace occupied')
        exec(compile(text,str(src),'exec'),vars(module))
        sys.modules['kernel']=module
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
        self.names=['gas1','ovenDial']
        self.paths=['/World/'+n for n in self.names]
        self.mic=self.load('instruments').Noise()
        self.simmer=self.fry=self.aroma=self.bake=0
        self.garlic=False

    def attach(self):
        self.zero={n:self.host.read(n)[1].copy() for n in self.names}
        self.state=s=self.code.Kitchen(self.code.Physics(),'station')
        s.cam='wide'
        s.track=None
        s.tick=0
        s.sync()
        self._hand=None
        self._fall=None
        self._dry=self.load("surfaces")
        self._raw=[self._dry.muscle(None,s,i,True) for i in range(16)]
        self._make_mesh()


    def read_dials(self):
        from scipy.spatial.transform import Rotation
        return {n:float(np.linalg.norm(Rotation.from_matrix(
                    self.host.read(n)[1]@r.T).as_rotvec())) for n,r in self.zero.items()}

    def _pads(self):
        for side in ('fr','fl'):
            names=['robot_'+side+'_link'+j for j in ('7','8')]
            (u,R),(v,S)=[self.host.read(n) for n in names]
            a=u+.000985*R[:,1]
            b=v-.000985*S[:,1]
            axis=R[:,2]-S[:,2]
            axis/=np.linalg.norm(axis)
            yield side,names,(a+b)*.5,(b-a)@axis,(a,b)

    def passive(self,i,dt):
        # Net load from the preceding 240 Hz native controller.
        if self._hand is None:return
        import carb
        k,side,names,pts,off,jaw=self._hand
        b=self.state.bodies[k]
        for n,p in zip(names,pts):
            key=PS.sdfPathToInt('/World/'+n)
            self.host.sim.apply_force_at_pos(self.host.sid,key,carb.Float3(*map(float,-b.force*.5)),
                    carb.Float3(*map(float,p)),'Force')

    @staticmethod
    def _inside(v,f,p):
        # Ray parity in an oblique direction through the actual closed
        # surface. AABB rejection alone must never create a grasp.
        if (p>v.max(axis=0)).any() or (p<v.min(axis=0)).any():return False
        axis=np.array([1.,.421387,.172831])
        a,b,c=v[f].transpose(1,0,2)
        d=b-a;e=c-a
        h=np.cross(axis,e)
        dot=lambda r,t:np.einsum('ij,ij->i',r,t)
        det=dot(d,h)
        inv=np.divide(1.,det,where=abs(det)>1.e-14,out=np.zeros_like(det))
        q=p-a
        u=dot(q,h)*inv
        r=np.cross(q,d)
        w=(r@axis)*inv
        t=dot(e,r)*inv
        return bool(((u>=0.)&(w>=0.)&(u+w<=1.)&(t>0.)).sum()%2)

    def _intercept(self,mid,gap,pts):
        c=self.code
        s=self.state
        if gap<=0. or gap>.064:return
        blade=s.bodies['blade']
        p=mid-blade.p
        # Real blade handle tubes, including the selected 6 mm rise.
        if .061<p[2]<.143 and abs(p[0])<.010 and gap<=.0182:
            grip=c.GRIP+[0.,0.,.006]
            v=grip[1:]-grip[:-1]
            e=np.array(pts)[:,None,:]-blade.p-grip[:-1]
            a=np.clip((v*e).sum(2)/(v*v).sum(1),0.,1.)
            dist=np.linalg.norm(e-a[:,:,None]*v,axis=2)
            rad=c.RADIUS[1:]*a+c.RADIUS[:-1]*(1.-a)
            if ((dist<=rad).all(axis=0)).any():
                D=np.array(pts)-blade.p
                da=D[1]-D[0]
                t=np.interp(p[2],grip[:,2],grip[:,1])
                if np.prod((D-[0,t,p[2]])@da)<0.:return 'blade',.0182
        for i,(v,f) in enumerate(self._raw):
            if s.cut[i//2]<=.99 or s.inpan[i]:continue
            k='m'+str(i);b=s.bodies[k]
            if all(self._inside(v,f,q-b.p) for q in pts):
                d=pts[1]-pts[0]
                if np.prod((np.array(pts)-b.p-[0.,0.,.015])@d)<0.:return k,gap

    def _act(self):
        s=self.state;c=self.code
        goal=None
        if self._fall is None:
            for side,names,mid,gap,pts in self._pads():
                if self._hand is None:
                    capture=self._intercept(mid,gap,pts)
                    if capture is None:continue
                    k,width=capture
                    self._hand=k,side,names,pts,s.bodies[k].p-mid,width
                if self._hand[1]!=side:continue
                k,_,_,_,off,width=self._hand
                b=s.bodies[k]
                target=mid+off
                if gap>width+.002 or gap<=0. or np.linalg.norm(target-b.p)>.041:
                    self._fall=k
                    self._hand=None
                else:
                    self._hand=k,side,names,pts,off,width
                    goal=target
                break
        if self._hand is None and self._fall is None:
            s.sub(None,None,0., "", (),0.)
            return None
        k=self._hand[0] if self._hand else self._fall
        b=s.bodies[k]
        mode='carry' if self._hand else 'drop'
        arg=()
        floor=.928 if -.747<b.p[0]<-.055 and -1.776<b.p[1]<-1.275 else .910
        fit=False
        if k=='blade' and goal is not None:
            for j,q in enumerate(c.ORIG):
                if s.cut[j]>=1.:continue
                # The 84 mm sharpened edge must span both halves, and
                # cross their seam while the command pushes downwards.
                if abs(b.p[0]-q[0])>.009 or abs(b.p[1]-q[1])>.012:continue
                if goal[2]>=b.p[2]:continue
                if b.p[2]>q[2]+.036 or b.p[2]<q[2]-.0003:continue
                mode='cut';arg=(q[2],.036,'thigh',j)
                floor=q[2]
                break
        elif k!='blade':
            i=int(k[1:])
            v,f=self._raw[i]
            xy=b.p[:2]-s.pan.p[:2]
            if np.linalg.norm(xy)<.16:
                fit=(np.sum((xy+v[:,:2])**2,axis=1)<.145**2).all()
                floor=s.pan.p[2]+(.009 if fit else .082)
        old=b.p.copy()
        s.sub(b,goal,floor,mode,arg,0.)
        landed=False
        if goal is None and b.normal>0:
            if fit:
                xy=b.p[:2]-s.pan.p[:2]
                if (np.sum((xy+v[:,:2])**2,axis=1)<.145**2).all() and not s.inpan[i]:
                    s.claim(c.MEAT,s.heat.raw[i])
                    s.inpan[i]=True
                    s.anchor(b,'pan')
                    landed=True
            if np.linalg.norm(b.v)<1.e-4:
                self._fall=None
        return dict(name=k,mode=mode,tip_m=old,position_m=b.p.copy(),goal_m=goal,normal_N=b.normal,
                    applied_N=np.linalg.norm(b.force),cut_id=arg[-1] if arg else None,landed=landed)


    def _make_mesh(self):
        # Locate the original selected vertex blocks by their full reset
        # vectors. Abort on mismatches instead of writing unrelated groups.
        self._blocks={}
        self._groups={}
        self._last={}
        for name in ('002_steel','001_satin','004_wet'):
            path='/World/Reset_05C1/Group'+name
            mesh=UsdGeom.Mesh.Get(self.host.stage,path)
            attr=mesh.GetPointsAttr()
            v=np.array(attr.Get(),np.float32)
            prim=mesh.GetPrim()
            self._groups[name[4:]]=(v,attr,mesh.GetExtentAttr(),prim.GetAttribute('primvars:displayColor'),
                                      prim.GetAttribute('primvars:sourceTemperature'))
        for k in ['blade']+['m'+str(i)for i in range(16)]:
            self._last[k]=self._signature(k)
            self._blocks[k]=[]
            for g,verts,colors,temps in self._part(k):
                values=self._groups[g][0]
                starts=np.where(np.all(np.abs(values-verts[0])<1.e-6,axis=1))[0]
                starts=[i for i in starts if i+len(verts)<=len(values) and np.allclose(values[i:i+len(verts)],verts,atol=3.e-6,rtol=0.)]
                if g=='wet' and self._blocks[k]:
                    # Coincident caps have identical vertices before the
                    # fracture. Each cap follows its own unique skin.
                    starts=[i for i in starts if i==self._blocks[k][-1].stop]
                if len(starts)!=1:raise RuntimeError(('110 mesh mismatch',k,g,len(verts),verts[0]))
                self._blocks[k].append(slice(int(starts[0]),int(starts[0])+len(verts)))
        self._temps=np.array(self._groups['wet'][4].Get())
        self._colors=np.array(self._groups['wet'][3].Get())
        if self._temps.shape!=(len(self._colors),):raise RuntimeError('unexpected temperature layout')

    def _part(self,k):
        h=self._dry
        m=h.Skin()
        if k=='blade':h.blades(m,self.state)
        else:h.muscle(m,self.state,int(k[1:]))
        for name,rows in m.by.items():
            for points,faces,colors,temps,ids in (rows[:len(rows)//2] if k=='blade' else rows):
                yield name,np.asarray(points,'f'),colors,temps

    def _signature(self,k):
        s=self.state;b=s.bodies[k]
        if k=='blade':return tuple(b.p)
        i=int(k[1:]);H=s.heat
        return (*b.p,b.yaw,np.linalg.norm(b.force) if b.gripped else 0.,
               H.mass[i],H.cooked[i],H.sear[i],H.core[i],H.edge[i],H.rim[i],H.film[i],s.inpan[i])

    def publish(self):
        self.ready()
        dirty=set()
        for k,parts in self._blocks.items():
            key=self._signature(k)
            if self._last[k]==key:continue
            for block,(g,v,c,t) in zip(parts,self._part(k),strict=True):
                self._groups[g][0][block]=v
                if g=='wet':
                    self._temps[block]=t
                    self._colors[block]=c
                dirty.add(g)
            self._last[k]=key
        if not dirty:return
        with Usd.EditContext(self.host.stage,self.host.stage.GetSessionLayer()):
            for g in dirty:
                v,attr,extent,color,temp=self._groups[g]
                attr.Set(Vt.Vec3fArray.FromNumpy(v))
                extent.Set(Vt.Vec3fArray.FromNumpy(np.vstack([v.min(0),v.max(0)])))
                if g=='wet':
                    color.Set(Vt.Vec3fArray.FromNumpy(self._colors.astype('f',copy=False)))
                    temp.Set(Vt.FloatArray.FromNumpy(self._temps.astype('f',copy=False)))


    def release(self):self.mic=None

    def observe(self,i,dt):
        s=self.state
        d=self.read_dials()
        if not i:
            s.impact=s.fracture=s.flow=s.drag=s.pressure=s.forceN=0.
            s.contactpair=''
            s.pan.J=s.ph.bowl.J=0.
        d['tool']=self._act()
        if i==self.steps_per_tick-1:
            s.impact+=s.pan.J
            u=min(1.,d['gas1']/math.radians(108))
            s.heat.burn=21.+155.*u if u>0 else 0.
            s.heat.ovencall=d['ovenDial']>=math.radians(5.)
            s.heat.tick(s,1,1)
            s.sync()
            s.tick+=1
            s.assigned+=.05
            s.material+=.05
        return d

    def project(self):
        s=self.state
        c=self.code
        a=snapshot(s.snapshot())
        r=_snapshot(a)
        self.assist+=sum(x['tool']['applied_N'] for x in self.rows if x['tool'])/12.
        hot=math.dist(s.pan.p,c.HOB)<.028
        dry=hot and min(s.heat.edge)>6 and s.heat.sauce==21 and s.heat.pan>119
        self.fry+=int(dry)
        self.aroma+=int(dry and self.garlic)
        self.garlic=s.used['garlic_clove']>=c.GRAM['garlic_clove']-1.e-7
        self.simmer+=int(hot and s.cover and s.heat.sauce>91)
        self.bake+=int(math.dist(s.pan.p,c.RACK)<.035 and all(s.placed) and s.heat.oven>119 and not s.cover)
        r['values'].update(lost_halves=int(np.sum(~s.inpan)),min_cheese_g=float(min(s.topping)),
           covered_simmer_s=self.simmer/20,chicken_fry_s=self.fry/20,garlic_fry_s=self.aroma/20,uncovered_bake_s=self.bake/20)
        lots={}
        for k,v in c.LOTS.items():
            q=v['issued']/c.GRAM[k]
            quantity=s.used[k]+(s.waste if k==c.THY else 0.)
            lots[k.replace('_',' ')]=dict(unit=v['unit'],issued=v['issued'],used=quantity*q,remaining=s.reserve[k]*q)
        r.update(native=a,lots=lots,min_support_N=s.pan.normal,max_speed_m_s=np.linalg.norm(s.pan.v),
                 substeps=self.rows,finger_m=[self.host.read('robot_fl_link'+j)[0] for j in ('7','8')])
        return r

    def surface(self):
        self.ready()
        s=self.state
        return {'/World/Reset_05C1/Group000_enamel':273.15+s.heat.pan,
                '/World/Reset_05C1/Group004_wet':273.15+float(np.mean(s.heat.edge))}
    def listen(self):return self.mic.sound(self.state,self.load('instruments').camera(self.state))


def _snapshot(s):
    cooked=s["cooked"]
    masses=s["meat_g"]
    if len(cooked)!=16 or len(s["placed"])!=8:
        raise ValueError("Wrong number of thighs or dumplings")
    solids=s["used_g"]
    shaped=[i for i,x in enumerate(s["shape"]) if x>0 and s["divided"][i]>0]
    placed=[i for i in shaped if s["placed"][i]]
    values=dict(halved_thighs=sum(c>.99 for c in s["cut"]),
                formed_dumplings=len(shaped),risen_dumplings=sum(s["rise"][i]>1 for i in placed),
                soft_onion_g=solids["onion"]*s["soft"],
                browned_edges_fraction=min(s["sear"]),min_golden_fraction=min(s["brown"]),
                raw_chicken_g=math.fsum(m*(1-x) for m,x in zip(masses,cooked)),
                thyme_left_g=solids["thyme_sprig"],
                crumb_g=(solids["self_raising_flour"]+solids["butter"])*s["crumb"],
                parsley_on_stew_g=solids["parsley"])
    if placed:
        values["min_cheese_g"]=min(s["cheese_g"][i] for i in placed)
    if s["assigned_s"]==0:
        values["raw_thighs"]=sum(s["cut"][j]==0 and max(cooked[2*j:2*j+2])==0 for j in range(8))
        values["cooked_thighs"]=sum(min(cooked[2*j:2*j+2])>0 for j in range(8))
    if all(s["inpan"]):
        values["lost_halves"]=len(s["inpan"])-sum(s["inpan"])
    return dict(values=values,served_ids=["d"+str(i) for i in placed],
                measured=dict(pan_normal_N=s["normal_N"],pan_speed_m_s=math.hypot(*s["velocity"]),
                              min_core_C=min(s["meat_core"]),min_cooked_fraction=min(cooked),
                              min_top_brown_fraction=min(s["brown"]),min_volume_ratio=min(s["rise"]),
                              flour_butter_crumb_equivalent_g=(solids["self_raising_flour"]+solids["butter"])*s["crumb"]),
                balance_g={k:[v,s["reserve_g"][k]] for k,v in solids.items()})
