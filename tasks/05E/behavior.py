"""05E egg213. Private physical station. The mobile robot alone issues actuator targets."""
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
        ns='_en26_05E_644'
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
        if host.task!='05E':raise RuntimeError('wrong station')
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

    # The selected solver dispatches a single active 4-DOF actor and
    # 12 material increments. A pair drives each native 120 Hz scale step.
    lot=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])

    def install(self):
        from pxr import PhysxSchema as X
        from scipy.spatial.transform import Rotation
        self.rotation=Rotation
        self.live=self.load('live')
        self.paths=['/World/Scale%d'%i for i in range(4)]
        st=self.host.stage
        for p in self.paths:
            root=st.GetPrimAtPath(p)
            rb=X.PhysxRigidBodyAPI.Apply(root)
            rb.CreateSolverPositionIterationCountAttr(16)
            rb.CreateSolverVelocityIterationCountAttr(4)
            rb.CreateSleepThresholdAttr(0.)
            rb.CreateEnableCCDAttr(True)
            foot=X.PhysxCollisionAPI.Apply(st.GetPrimAtPath(p+'/Foot'))
            foot.CreateContactOffsetAttr(.0005)
            foot.CreateRestOffsetAttr(0.)
            X.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
        for p in st.Traverse():
            if p.IsA(P.Scene):X.PhysxSceneAPI.Apply(p).CreateEnableCCDAttr(True)
        self.sound=self.live.Sound()
        self.clamp=None
        self.falling=None
        self.jaw=None
        self.batch=self.code.Batch()
        # Recreate the solver's attribute handles in a scratch stage only.
        # The selected stage owns all live bodies, materials and topology.
        scratch=Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(scratch,'/World')
        tex=Path(self.host.root)/'material05'
        tex.mkdir()
        self.scene=self.load('scene').Scene(scratch,self.batch,tex,None)
        if any(not st.GetPrimAtPath(p) for p in self.scene.parts):
            raise RuntimeError('lot mesh missing from selected 05E')
        self.fields={}

    def attach(self):
        import omni.physics.tensors as tensors
        h=self.host
        h.sim.simulate(.00001,0.)
        h.sim.fetch_results()
        n=self.live.Native.__new__(self.live.Native)
        self.scale=n
        n.tensor=tensors.create_simulation_view('numpy',h.sid)
        n.sim=h.sim
        n.bodies=n.tensor.create_rigid_body_view('/World/Scale*')
        n.slots=np.asarray([self.paths.index(str(p)) for p in n.bodies.prim_paths])
        n.order=np.argsort(n.slots)
        n.ids=np.arange(4,dtype=np.uint32)
        n.force=np.zeros((4,3),'f')
        n.zeros=n.force.copy()
        n.pos=n.bodies.get_transforms().copy()
        n.velocity=n.bodies.get_velocities().copy()
        if n.pos.shape!=(4,7) or not np.allclose(n.bodies.get_masses().ravel()[n.order],self.code.TARE,atol=1e-4):
            raise RuntimeError('scale mass or order')
        n.N=np.zeros(4)
        n.Ncontact=np.zeros(4)
        n.support=[]
        n.loads=[]
        n.simtime=.00001
        n.contact=None
        self.state=self.batch
        for _ in range(8):
            for k in range(12):n.advance(self.state.loads)
            n.feedback(self.state)
        n.z0=n.pos[n.order,2].astype(float)
        self.touch.take()
        h.hits.clear()
        class Loads:
            def __init__(self):self.samples=[]
            def advance(self,load):self.samples.append(load.copy())
            def feedback(self,s):pass # Native.feedback after all six real fetches
        self.state.native=Loads()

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

    def local(self,p):
        return self.lot@(p-self.code.ORIGIN)

    def grasp(self):
        # A narrow pad pinch on the measured handle, a folded sheet edge,
        # or a separated round. No transfer by identity or process phase.
        s=self.state
        c=self.code
        pads=list(self.pads())
        if self.clamp is not None:
            side,i,offset,r0,a0,width=self.clamp
            for who,names,centre,R,gap,axis,points in pads:
                if who!=side:continue
                point=self.local(centre+R@offset)
                if (gap>width+.001 or np.linalg.norm(point-s.q[i,:3])>.038):break
                change=self.lot@(R@r0.T)@self.lot.T
                a=a0-self.rotation.from_matrix(change).as_rotvec()[1]
                self.jaw=(names,points,gap,width)
                return i,np.r_[point,a],True,(i==c.SH and gap<width-.003)
            self.clamp=None
            self.falling=i
        self.jaw=None
        if self.falling is not None:
            i=self.falling
            if s.zone[i]==5 or np.max(abs(s.v[i]))>.004:
                return i,s.q[i].copy(),False,False
            self.falling=None
        for who,names,centre,R,gap,axis,points in pads:
            p=self.local(centre)
            d=self.lot@axis
            for i,q in enumerate(s.q):
                x,y,z=p-q[:3]
                if i==c.KN:
                    if not (-.160<=y<=-.071 and abs(z-.071)<.010 and abs(x)<.010 and abs(d[1])<.35):continue
                    width=.021
                elif i==c.SH:
                    if not (.008<=z<=.073 and abs(d[2])<.35 and math.hypot(x,y)<.020):continue
                    width=.048
                elif i>=22:
                    if not (abs(x)<=.088 and abs(y)<=.066 and abs(z-.0014)<=.002 and abs(d[2])>.9):continue
                    width=.0028
                else:
                    fruit,j=divmod(i,10)
                    if (j and s.bonds[fruit,j-1]) or (j<9 and s.bonds[fruit,j]):continue
                    along=np.array([math.cos(q[3]),0.,math.sin(q[3])])
                    radial=np.array([x,y,z])
                    axial=radial@along
                    if (abs(axial)>c.TH[i]/2 or np.linalg.norm(radial-axial*along)>c.RAD[i]):continue
                    t=abs(d@along)
                    width=c.TH[i]*t+2*c.RAD[i]*math.sqrt(max(0.,1-t*t))
                # Both surfaces must close around the same material.
                normal=(p-q[:3])@d if i<20 else (x*d[0]+(z-.071)*d[2] if i==20 else
                        x*d[0]+y*d[1] if i==21 else (z-.0014)*d[2])
                if gap<width*.5 or gap+2*abs(normal)>width+.0001:continue
                self.clamp=(who,i,R.T@(c.world(q[:3])-centre),R,q[3],width)
                self.jaw=(names,points,gap,width)
                return i,q.copy(),True,False
        return -1,None,False,False

    def passive(self,i,dt):
        if i==0:
            s=self.state
            s.native.samples.clear()
            self.scale.loads.clear()
            self.scale.support.clear()
            idx,target,self.gripping,self.gate=self.grasp()
            s.step(idx,target,self.gripping,self.gate)
            if len(s.native.samples)!=12:raise RuntimeError('missing material increments')
        if self.gripping:
            names,points,gap,width=self.jaw
            self.force_on_jaws(names,points,-self.lot.T@self.state.external[:3])

    def advance(self,dt):
        if not self.pending or not math.isclose(dt,self.code.H*2):raise RuntimeError('wrong native step')
        n=self.scale
        for _ in range(2):n.advance(self.state.native.samples[len(n.loads)])

    def observe(self,i,dt):
        n=self.scale
        if i==5:n.feedback(self.state)
        return dict(load_N=n.support[-1][0],support_N=n.support[-1][1])

    def project(self):
        s=self.state
        if s.tick!=self.tick:raise RuntimeError('material clock mismatch')
        v=s.metrics()
        held=self.clamp is not None
        items={}
        for i in self.code.R:
            plates=[j for j,g in enumerate(v['plates']) if i in g]
            if len(plates)>1:raise RuntimeError('duplicate plate')
            items[str(i)]=dict(kind='round',origin='aubergine1' if i<10 else 'aubergine2',
                    zone='plate_'+'ab'[plates[0]] if plates else '-',
                    support_N=v['load_N'][2+plates[0]] if plates else 0.)
        free=s.active==-1 and v['velocity_max']<.05 and v['blotted']==16 and v['min_blot_Ns']>0
        F=s.external.copy() if self.tick else None
        if held:self.assist+=float(np.linalg.norm(F[:3]))
        return dict(values=v,items=items,support_N=min(v['support_N'][2:]) if free else 0.,
                    grip=held,actuator=s.active,jaw=self.clamp[0] if held else None,
                    gate_open=self.gate if self.tick else None,material_wrench=F,
                    pose=s.q,velocity=s.v,bonds=s.bonds,scale_steps=self.rows,
                    scale_poses=self.scale.pos[self.scale.order])

    def publish(self):
        st=self.host.stage
        edits=[]
        for attr,kind,data in self.scene.prepare():
            target=st.GetAttributeAtPath(attr.GetPath())
            if not target:raise RuntimeError(str(attr.GetPath()))
            edits.append((target,kind,data))
        self.scene.publish(edits)

    def surface(self):
        self.ready()
        s=self.state
        out={}
        for p,(i,n,name) in self.scene.parts.items():
            if n is not None:T=s.temp[n]
            elif i is not None and i<20:T=np.mean(s.T[i])
            elif i is not None and i<22:T=s.toolT[i-20]
            elif i is not None:T=self.scene.sample(p,s.q[i:i+1,:3])[0]
            elif p in self.scene.trees:T=np.mean(self.scene.trees[p][1])
            else:continue
            out[p]=273.15+float(T)
        self.spatial_paths=tuple(out)
        return out

    def surface_at(self,path,xyz):
        p=(np.asarray(xyz)-self.code.ORIGIN)@self.lot.T
        return self.scene.sample(path,p)+273.15

    def listen(self):return self.sound.render(self.state)
    def release(self):self.scale=self.batch=None
