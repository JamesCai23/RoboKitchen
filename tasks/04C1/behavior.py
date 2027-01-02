"""04C1 tofu119. Private physical station. The mobile robot alone issues actuator targets."""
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
        ns='_en26_04C1_644'
        if ns not in sys.modules:
            pkg=ModuleType(ns)
            pkg.__path__=[str(task)]
            pkg.__file__=str(task/'__init__.py')
            sys.modules[ns]=pkg
        elif sys.modules[ns].__path__!=[str(task)]:raise RuntimeError('mixed task versions')
        def load(m):return importlib.import_module(ns+'.'+m)
    return load


class HeatKey:
    """Visible, fixed pressure key. Only a finger's face-normal impulse can toggle it."""
    def __init__(self,host,name,centre,axis):
        from pxr import UsdGeom as G, UsdPhysics as P, PhysxSchema as X, Gf, PhysicsSchemaTools as S
        self.h=host;self.name=name;self.axis=axis
        self.active=False;self.latched=False;self.free=0;self.presses=0;self.peak=0.
        self.centre=np.array(centre,dtype=float)
        path='/World/'+name
        self.key=S.sdfPathToInt(path)
        self.fingers={S.sdfPathToInt('/World/robot_'+s+'_link'+n) for s in ('fl','fr') for n in ('7','8')}
        p=G.Xform.Define(host.stage,path)
        p.AddTranslateOp().Set(Gf.Vec3d(*map(float,centre)))
        rigid=P.RigidBodyAPI.Apply(p.GetPrim());rigid.CreateKinematicEnabledAttr(True)
        X.PhysxContactReportAPI.Apply(p.GetPrim()).CreateThresholdAttr(0.)
        def shape(label,r,h,x,col):
            a=G.Cylinder.Define(host.stage,path+'/'+label)
            a.CreateRadiusAttr(r);a.CreateHeightAttr(h)
            a.CreateAxisAttr('XY'[axis])
            offset=[0.,0.,0.];offset[axis]=x
            a.AddTranslateOp().Set(Gf.Vec3d(*offset))
            a.CreateDisplayColorAttr([col])
            return a
        shape('Bezel',.024,.009,.007,(.085,.082,.082))
        cap=shape('Key',.019,.008,0.,(.04,.13,.17))
        P.CollisionAPI.Apply(cap.GetPrim())
        X.PhysxCollisionAPI.Apply(cap.GetPrim()).CreateContactOffsetAttr(.0005)
        self.light=cap.GetDisplayColorAttr()
        icon=G.BasisCurves.Define(host.stage,path+'/Power')
        angles=np.linspace(.23*math.pi,1.77*math.pi,32)
        points=[(.011*math.sin(t),.011*math.cos(t))for t in angles]+[(0.,.002),(0.,.013)]
        icon.CreatePointsAttr([(-.005,x,y) if not axis else (x,-.005,y)for x,y in points])
        icon.CreateTypeAttr('linear');icon.CreateCurveVertexCountsAttr([32,2])
        icon.CreateWidthsAttr([.002]);icon.SetWidthsInterpolation('constant')
        icon.CreateDisplayColorAttr([(.89,.92,.9)])
        self.shown=False
    def publish(self):
        if self.shown!=self.active:
            self.light.Set([(.96,.19,.02) if self.active else (.04,.13,.17)])
            self.shown=self.active
    def sense(self):
        h=self.h
        impulse=0.
        if any(self.name in pair for pair in h.hits):
            headers,data=h.sim.get_contact_report()[:2]
            for r in headers:
                if not ((r.actor0==self.key and r.actor1 in self.fingers) or
                        (r.actor1==self.key and r.actor0 in self.fingers)):continue
                for j in range(r.contact_data_offset,r.contact_data_offset+r.num_contact_data):
                    pt=data[j]
                    if pt.position[self.axis] <= self.centre[self.axis]-.001 and abs(pt.normal[self.axis])>.65:
                        impulse+=abs(float(pt.impulse[self.axis]))
        self.peak=max(self.peak,impulse)
        if impulse>=.0003:
            if not self.latched:
                self.active=not self.active
                self.presses+=1
            self.free=0;self.latched=True
        elif impulse>0:self.free=0
        else:
            self.free+=1
            if self.latched and self.free>=12:
                # A bounce is not a second press. The finger must leave
                # the area in front of the key before it can latch again.
                near=False
                for side in ('fl','fr'):
                    for n in ('7','8'):
                        p=self.h.read('robot_'+side+'_link'+n)[0]
                        if np.linalg.norm(p-self.centre)<.052:near=True
                if not near:self.latched=False

class Adapter:
    substeps=1
    steps_per_tick=12

    def __init__(self,host):
        self.host=host
        if host.task!='04C1':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('dynamics')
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
        from types import SimpleNamespace
        from scipy.signal import lfilter
        import ast
        self.paths=['/World/Curd%dLeaf%d'%(i,j) for i in range(4) for j in range(2)]
        s=self.host.stage
        self.key=HeatKey(self.host,'MicrowavePower',(1.563,-.25,.84),0)
        knob=s.GetPrimAtPath('/World/Knob1')
        P.RigidBodyAPI(knob).CreateKinematicEnabledAttr(False)
        P.Joint.Get(s,'/World/Knob1/guide').CreateJointEnabledAttr(True)
        self.angle=0.
        self.batch=self.code.Batch(SimpleNamespace(s=s,prefix='Curd',bodies=self.paths,offset=np.zeros(3)),'robot')
        self.curd_paths=list(self.paths)
        self.paths=self.paths+['/World/Knob1','/World/MicrowavePower']
        for joint in self.batch.hinges+[v[3] for v in self.batch.joints]:
            joint.CreateJointEnabledAttr(True)
        self.knife=s.GetPrimAtPath('/World/FoodWork/Knife')
        self.grip=None
        self.fry=0.
        self.loaded=None
        self.turn=0.
        self.last=None
        src=Path(self.code.__file__).with_name('sensors.py')
        tree=ast.parse(src.read_text())
        tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Audio']
        ns={**vars(self.code),'lfilter':lfilter}
        exec(compile(tree,str(src),'exec'),ns)
        self.sound=ns['Audio']()

    def attach(self):
        from types import SimpleNamespace
        import omni.physics.tensors as tensors
        h=self.host
        h.sim.simulate(.00001,0.)
        h.sim.fetch_results()
        b=self.state=self.batch
        b.attach(SimpleNamespace(view=tensors.create_simulation_view('numpy',h.sid)))
        self.touch.take()
        h.hits.clear()
        self.interfaces=0
        self.zero=self.host.read("Knob1")[1].copy()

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

    def locate(self):
        b=self.state
        c=self.code
        knife=b.knife
        # Direct measured finger closure on the actual tapered walnut
        # handle. Position command is always relative to the two pads.
        for who,names,centre,r,gap,axis,points in self.pads():
            if self.grip is not None and self.grip[0]!=who:continue
            if self.grip is None:
                U=c.Rotation.from_euler('z',b.knife_yaw).as_matrix()
                p=U.T@(centre-knife.p)
                tips=c.tools.TANG
                if not tips[0,0]<p[0]<tips[1,0]:continue
                z=np.interp(p[0],tips[:,0],tips[:,2])
                rad=np.interp(p[0],tips[:,0],c.tools.TANG_RADII)
                if math.hypot(p[1],p[2]-z)>rad or abs(axis@U[:,0])>.3:continue
                normal=abs(axis@U@np.array([0.,p[1],p[2]-z]))
                if not rad<gap<=2*rad-2*normal:continue
                self.grip=(who,r.T@(knife.p-centre),r.T@U,2*rad)
            _,off,basis,width=self.grip
            target=r@off+centre
            if gap>width+.001 or gap<0 or np.linalg.norm(target-knife.p)>.045:
                self.grip=None
                b.blade=None
                break
            b.blade=target
            direction=r@basis[:,0]
            b.knife_yaw=math.atan2(direction[1],direction[0])
            self.handle=(names,points)
            # Identify which seam the physical knife intersects. Batch.cut
            # still tests actual material position, depth and applied work.
            q=knife.p
            across=abs(direction[1])>abs(direction[0])
            possible=[]
            def test(pt,action):
                possible.append((np.linalg.norm(pt[:2]-q[:2]),action))
            test(b.pos.mean(axis=0),('quarter',int(not across)))
            if across:
                for i in range(3):test((c.NORI[i]+c.NORI[i+1])*.5,('nori',i))
            else:
                for i,p in enumerate(b.pos):test(p,('slit',i))
                for i in range(2):test(c.CHEESE[2*i:2*i+2].mean(axis=0),('cheese',i))
            b.mode=min(possible)[1]
            return
        b.mode=None

    def passive(self,i,dt):
        b=self.state
        if b.mask.any() or b.drive_sticks or b.rest:raise RuntimeError('unauthorized fixture or static solve')
        if i==0:
            self.angle=float(np.linalg.norm(self.code.Rotation.from_matrix(self.host.read('Knob1')[1]@self.zero.T).as_rotvec()))
            b.burner=bool(self.angle>math.radians(.1))
            b.mw=bool(self.key.active and b.door<2.)
            self.locate()
            self.integration=b.advance()
        if next(self.integration)!=i:raise RuntimeError('tofu substep gap')
        if self.grip is not None:
            self.force_on_jaws(*self.handle,-b.knife.impulse/.05)

    def observe(self,i,dt):
        self.key.sense()
        b=self.state
        if i==11:
            if next(self.integration,None) is not None:raise RuntimeError('extra tofu steps')
            if not math.isclose(b.t,self.n*dt):raise RuntimeError('tofu time')
        return i

    def project(self):
        b=self.state
        c=self.code
        r=b.observation()
        mass=b.mass_report()
        if self.grip is not None:self.assist+=float(np.linalg.norm(b.knife.impulse)/.05)
        if self.loaded is None and b.wave_seconds>0 and b.food.microwave>0:self.loaded=b.food.microwave
        if self.tick and all(b.pan_touch) and b.food.pan['sake']==0:self.fry+=.05
        if self.last is not None:
            for j in range(4):
                if abs(b.angle[j]-self.last[j])<=.001:continue
                for e in self.contacts:
                    if any(p.startswith(self.paths[j*2]) or p.startswith(self.paths[2*j+1]) for p in e['pair']):
                        self.turn=max(self.turn,np.linalg.norm(np.cross(np.array(e['point_m'])-b.pos[j],e['impulse_Ns']))/.05)
        self.last=b.angle.copy()
        counts={kind:sum(a==kind for a,_ in b.cuts) for kind in ('quarter','cheese','nori')}
        seated=b.seated & (np.asarray(r['cheese_engagement_m'])>0)& ~b.hinge_broken
        wrapped=seated & b.seam & (b.overlap>0)
        served=wrapped & (np.linalg.norm(b.pos[:,:2]-c.PLATE[:2],axis=1)<.095)&(abs(b.pos[:,2]-c.PLATE[2]-c.SZ/2)<.00065)
        ids=['steak'+str(i) for i in np.flatnonzero(served)]
        curd=sum(mass['tofu_remaining_g'])+b.food.paper_g+mass['tofu_vapour_g']
        if abs(curd-300.)>1.e-5:raise RuntimeError('curd mass mismatch')
        lots={}
        for name,key,scale,unit in [('potato starch','potato_starch',1.,'g'),('vegetable oil','vegetable_oil',13.8,'tbsp'),
                                   ('sake','sake',14.85,'tbsp'),('mirin','mirin',16.8,'tbsp'),('soy sauce','soy_sauce',17.4,'tbsp')]:
            qty=c.ISSUE[key]/scale
            left=round(mass['cup_gross_g'][key]-44.,10)/scale
            if not -1.e-8<=left<=qty+1.e-8:raise RuntimeError('cup closure')
            left=min(qty,max(0.,left))
            lots[name]=dict(issued=qty,unit=unit,used=qty-left,remaining=left)
        for name,n,unit,qty in [('firm tofu',counts['quarter']==2,'g',curd),
                             ('melting cheese',counts['cheese']==2,'slice',sum(mass['cheese_g'])/18.),
                             ('nori',counts['nori']==3,'sheet',sum(mass['strip_g'])/2.8)]:
            lots[name]=dict(unit=unit,issued=qty,used=qty*int(n),remaining=qty*int(not n))
        v=dict(intact_tofu_blocks=int(not counts['quarter']),wrapped_packets=sum(wrapped),
            microwave_W_at_load=self.loaded if self.loaded is not None else b.food.microwave,
            microwave_s=b.wave_seconds,paper_gain_g=b.food.paper_g,
            slit_tofu=sum((abs(b.slit-.0145)<.0005)& ~b.hinge_broken),cheese_inserts=sum(seated),
            starch_wrapped_nori=sum(wrapped&(b.food.adhered['potato_starch']>0)),fry_s=self.fry,
            min_face_brown_fraction=np.min(b.food.brown),turn_torque_Nm=self.turn,
            min_sauce_film_g=np.min(np.sum(r['coating_g'],axis=1)),enclosed_cheese=sum(wrapped),wrapped_steaks=len(ids))
        return dict(control=dict(button=self.key.active,presses=self.key.presses,peak_Ns=self.key.peak,mw_enabled=b.mw,door_deg=b.door,actual_W=b.food.microwave,knob_rad=self.angle,burner_W=b.food.watts,pan_C=b.food.pan_C),values=v,lots=lots,served_ids=ids,max_speed_m_s=np.max(np.linalg.norm(b.vel[:,:3],axis=1)),
                min_support_N=min(b.normals),centres_m=b.pos,body_v=b.vel,body_angle=b.angle,support_N=b.normals,
                blade_m=b.knife.p,blade_v=b.knife.v,stock_cuts=counts,mass=mass,heat_C=b.food.T,pinch=self.grip is not None)

    def publish(self):
        from pxr import Gf
        self.key.publish()
        if self.knife:
            b=self.state
            self.knife.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*b.knife.p))
            self.knife.GetAttribute('xformOp:rotateZ').Set(math.degrees(b.knife_yaw))

    def surface(self):
        self.ready()
        return {p:float(self.state.food.T[i//2,2])+273.15 for i,p in enumerate(self.curd_paths)}
    def listen(self):return self.sound.sample(self.state,self.ears[-1].mean(axis=0))
    def release(self):self.batch=None
