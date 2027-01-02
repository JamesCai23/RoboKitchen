"""Measured rigid bodies. The external clamp, scoop and blade provide bounded wrenches."""
from .art import *
from .contact import Patches
from .wrenches import Wrenches

from collections import deque
import time
def prepare(stage):
    global PhysicsSchemaTools
    from pxr import PhysxSchema,PhysicsSchemaTools,UsdLux
    scenes=[p for p in stage.Traverse()if p.IsA(UsdPhysics.Scene)]
    if not scenes:
        scenes=[UsdPhysics.Scene.Define(stage,'/World/ScaleGravity').GetPrim()]
    for p in scenes:
        u=UsdPhysics.Scene(p)
        u.CreateGravityDirectionAttr(Gf.Vec3f(0.,0.,-1.));u.CreateGravityMagnitudeAttr(9.81)
        a=PhysxSchema.PhysxSceneAPI.Apply(p)
        a.CreateEnableGPUDynamicsAttr(False);a.CreateBroadphaseTypeAttr('MBP');a.CreateSolverTypeAttr('TGS')
    root=stage.GetPrimAtPath(PATH)
    for p in root.GetChildren():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
            a=PhysxSchema.PhysxRigidBodyAPI.Apply(p)
            a.CreateSleepThresholdAttr(0.);a.CreateSolverPositionIterationCountAttr(15);a.CreateSolverVelocityIterationCountAttr(4)
        for c in p.GetChildren():
            if c.HasAPI(UsdPhysics.CollisionAPI):
                PhysxSchema.PhysxCollisionAPI.Apply(c).CreateContactOffsetAttr(.000145)
    for j,dest in enumerate([C,.5*(S['a']+S['b'])]):
        u=UsdLux.RectLight.Define(stage,'/World/FruitSoftbox'+str(j))
        u.CreateWidthAttr(.117);u.CreateHeightAttr(.384);u.CreateIntensityAttr(4480.)
        u.CreateColorAttr(Gf.Vec3f(.985,.966,.915))
        eye=dest+O+[-.268,-.203,.508]
        u.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*(dest+O)),Gf.Vec3d(*Y)).GetInverse())
ZERO=np.zeros(3)
def xyz(q):return np.array([q[i]for i in range(3)])
def cap(v,m):
    n=float(np.linalg.norm(v))
    return v if n<=m else v*(m/n)
def cross(a,b):
    x,y,z=a;u,v,w=b
    return np.array([y*w-z*v,z*u-x*w,x*v-y*u])
def mats(a):return Rot.from_matrix(a,assume_valid=True)
def js(d):
    return json.dumps(d,default=lambda q:q.tolist()if hasattr(q,'tolist')else str(q),separators=(',',':'))
class Engine:
    def __init__(self,s,eng,sim,sid,out):
        self.data=json.loads((WORK/'body.json').read_text())
        self.out=out;self.eng=eng;self.sim=sim;self.sid=sid;self.stage=s
        self.paths={k:PATH+'/'+k for k in self.data}
        # Native views are in backend order. Require a complete mapping before
        # indexing them. Every authored origin is its physical centre of mass.
        import omni.physics.tensors as tensors
        self.sv=tensors.create_simulation_view('numpy',sid)
        self.bodies=self.sv.create_rigid_body_view(list(self.paths.values()))
        names=list(self.bodies.prim_paths)
        if len(names)!=len(self.paths) or set(names)!=set(self.paths.values()):
            raise RuntimeError(('incomplete native views',names))
        self.ids={k:names.index(v) for k,v in self.paths.items()}
        self.order=np.array(list(self.ids.values()),dtype=np.intp)
        self.native_idx=np.arange(len(names),dtype=np.uint32)
        self.force=np.zeros((len(names),3))
        self.tau=np.zeros_like(self.force)
        if np.max(np.abs(self.bodies.get_coms()[:,:3]))>1.e-7:
            raise RuntimeError('Missing COM correction for native forces')
        self.start={k:np.array(v['start'])for k,v in self.data.items()}
        self.mass={k:v['kg']for k,v in self.data.items()}
        self.J={k:np.array(v['J'])for k,v in self.data.items()}
        self.cm={k:np.array(self.data[k]['centre'])for k in NAMES}
        self.t=0.;self.tick=0;self.dt=1./240;self.sub=0
        self.prev=None;self.table={};self.error=None
        self.read()
        for k,path in self.paths.items():
            state=eng.get_rigidbody_transformation(path)
            if not state['ret_val'] or np.linalg.norm(xyz(state['position'])-O-self.x[k])>1.e-5:
                raise ArithmeticError('Invalid native rigid body '+path)
        if not np.allclose(self.bodies.get_masses()[self.order,0],list(self.mass.values()),rtol=1.e-5):
            raise ArithmeticError('Mismatched native mass')
        self.hold={k:(self.start[k],I)for k in [*NAMES,*TOOLS]}
        self.active=set()
        if list(self.data)[:12]!=NAMES:raise ValueError('Unexpected wedge order')
        self.batch=Wrenches(self)
        self.report=None
        self.patches=None
        self.report_steps=0;self.warned=False
        try:
            self.patches=Patches(s,self.paths,self.sv)
            print('CONTACT_TENSORS',len(self.patches.keys),'pairs',flush=True)
        except Exception as e:
            print('CONTACT_REPORTS',repr(e),flush=True)
            self.report=sim.subscribe_contact_report_events(self.callback)
        self.traces=(out/'physics.jsonl').open('w',buffering=1)
        self.marks=(out/'events.jsonl').open('w',buffering=1)
        self.focus='reset';self.action='tare';self.obj=NAMES[0];self.old=set()
        self.net={j:None for j in S}
        self.valid={j:False for j in S}
        self.hist={j:deque(maxlen=7)for j in S}
        self.tare={j:None for j in S}
        self.cell={j:0. for j in S}
        self.clear()
        self.camera=None
        self.braced=()
        self.ramp=None
        from .fruit import Fruit
        self.f=Fruit(self)
    def clear(self):
        self.contacts={};self.loads={};self.sound=[];self.samples=[];self.onset={}
    def read(self):
        self.raw=self.bodies.get_transforms()[self.order]
        p=self.raw[:,:3].astype(float)-O
        Q=Rot.from_quat(self.raw[:,3:].astype(float)).as_matrix()
        if self.prev is None:self.prev=(p,Q)
        pp,QQ=self.prev
        self.x=dict(zip(self.paths,p));self.A=dict(zip(self.paths,Q))
        v=(p-pp)/self.dt
        w=mats(Q@QQ.transpose(0,2,1)).as_rotvec()/self.dt
        self.state=p,Q,v,w
        self.v=dict(zip(self.paths,v));self.w=dict(zip(self.paths,w))
        self.prev=p,Q
    def label(self,i):
        if i not in self.table:
            path=str(PhysicsSchemaTools.intToSdfPath(i))
            self.table[i]=path.split(PATH+'/')[-1].split('/')[0]if PATH+'/'in path else path
        return self.table[i]
    def callback(self,headers,data):
        try:
            for h in headers:
                if not h.num_contact_data:continue
                a,b=self.label(h.actor0),self.label(h.actor1)
                if not a or a.startswith('/'):a=self.label(h.collider0)
                if not b or b.startswith('/'):b=self.label(h.collider1)
                pair='|'.join(sorted([a,b]))
                v=self.contacts.setdefault(pair,[0.,0.,0.,0.,0.,0.])
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    d=data[i];u=d.impulse
                    x,y,z=u.x,u.y,u.z
                    v[2]=min(v[2],float(d.separation))
                    L=math.sqrt(x*x+y*y+z*z)
                    if L==0.:continue
                    self.onset.setdefault(pair,self.sub)
                    if pair=='seed_web|waste':self.support_impulse+=abs(z)
                    v[0]+=L;v[1]+=abs(z)
                    p=d.position
                    v[3]+=L*(p.x+1.604);v[4]+=L*(p.y-.280);v[5]+=L*(p.z-.910)
        except Exception as err:self.error=err
    def observe_contacts(self):
        if self.patches is not None:
            try:
                self.support_impulse=self.patches.sample(self.sub)
                return
            except (ValueError,RuntimeError) as err:
                # No stepping, clock change, or lost impulse on fallback.
                if not self.warned:
                    self.warned=True
                    print('CONTACT_DIRECT',self.tick,self.sub,err,flush=True)
                self.callback(*self.sim.get_contact_report()[:2])
        self.report_steps+=1
        if self.error:raise self.error
    def load(self,k,F,source,M=ZERO):
        # Sum each source's actual force and moment about the measured COM.
        # Submit a single world wrench per body before this substep. Opposed
        # off-centre point forces in shank05 have net force 0 and moment M.
        i=self.ids[k]
        self.force[i]+=F
        self.tau[i]+=M
        row=self.loads.setdefault(k+' '+source,[0.,0.,0.,0.,0,None])
        n=math.sqrt(F@F)
        if n>=row[0]:row[-1]=[self.sub,self.x[k],F,M]
        row[0]=max(row[0],n);row[1]=max(row[1],math.sqrt(M@M));row[2]+=n*self.dt
        row[3]+=float(F@self.v[k]+M@self.w[k])*self.dt;row[4]+=1
    def apply(self):
        self.bodies.apply_forces_and_torques_at_position(
            self.force.astype('f'),self.tau.astype('f'),None,self.native_idx,True)
        self.force.fill(0.);self.tau.fill(0.)
    def fixture(self):
        if self.ramp is not None:
            start,end,aim=self.ramp
            self.hold['knife']=(start+(end-start)*((self.sub+1)/12.),aim)
        keys=list(self.hold)
        if not keys:return
        A=np.asarray([self.A[k] for k in keys])
        p=np.asarray([self.hold[k][0] for k in keys])
        Q=np.asarray([self.hold[k][1] for k in keys])
        m=np.asarray([self.mass[k] for k in keys])[:,None]
        J=np.asarray([self.J[k] for k in keys])
        freq=np.asarray([61. if k in TOOLS else (110. if k in self.braced else 73.) for k in keys])[:,None]
        AT=A.transpose(0,2,1)
        v=np.asarray([self.v[k] for k in keys]);w=np.asarray([self.w[k] for k in keys])
        x=np.asarray([self.x[k] for k in keys])
        r=mats(Q@AT).as_rotvec()
        force=m*(freq*freq*(p-x)-1.71*freq*v+9.81*Z)
        alpha=freq*freq*r-1.71*freq*w
        moment=np.einsum('ijk,ik->ij',A,J*np.einsum('ijk,ik->ij',AT,alpha))
        for value,limit in [(force,np.minimum(19.,m*79.)),(moment,np.minimum(.87,J.max(1,keepdims=True)*2350))]:
            value*=np.minimum(1.,limit/np.maximum(1.e-20,np.linalg.norm(value,axis=1,keepdims=True)))
        for k,F,M in zip(keys,force,moment):
            self.load(k,F,'grasp'if k in self.active else 'dock',M)
    def weigh(self):
        for j in S:
            key='scale_'+j+'|tray_'+j
            F=self.contacts.get(key,[0.,0.])[1]
            g=1000.*F/9.81;self.cell[j]=g
            q=self.hist[j];q.append(g)
            self.valid[j]=bool(len(q)==q.maxlen and max(q)-min(q)<1.65 and min(q)>300.)
            if self.valid[j]:
                if self.tare[j]is None:self.tare[j]=float(np.mean(q))
                self.net[j]=float(np.mean(q))-self.tare[j]
    def record(self):
        obj=dict(tick=self.tick,dt=self.dt,report_substeps=self.report_steps,positions=self.x,rotations=self.A,linear_m_s=self.v,angular_rad_s=self.w,loads=self.loads,contacts=self.contacts,
             interactions=self.samples,food=self.f.record(self),actual_g=self.cell,tare_g=self.tare,net_g=self.net,valid=self.valid,
             emitted=self.sound,action=self.action,view=self.focus)
        self.traces.write(js(obj)+'\n')
    def mark(self,name):
        d=dict(event=name,tick=self.tick,food=self.f.record(self),net=self.net,tare=self.tare,valid=self.valid,positions=self.x)
        self.marks.write(js(d)+'\n')
        print('EVENT',name,self.tick,'joined',d['food']['joined_cuts'],'net',self.net,'waste',d['food']['scrap_capture_pct'],flush=True)
    def solve(self,due_ns):
        # Only this worker may touch the live tensors during a solve.
        # Every input is applied at or after its original 20 Hz release time.
        remaining=due_ns-time.monotonic_ns()
        if remaining>0:time.sleep(remaining*1.e-9)
        self.physics_ns=time.monotonic_ns()
        self.clear()
        self.batch.begin(self)
        self.report_steps=0
        for self.sub in range(12):
            self.batch.fixture(self)
            self.f.react(self)
            self.apply()
            self.support_impulse=0.
            self.sim.simulate(self.dt,self.t);self.sim.fetch_results()
            self.observe_contacts()
            self.t+=self.dt;self.read();self.f.post_web(self,self.support_impulse/self.dt)
        self.batch.finish(self)
        if self.patches is not None:self.patches.flush(self.contacts,self.onset)
        self.solved_ns=time.monotonic_ns()

    def step(self,n=1):
        for _ in range(n):
            self.camera.advance(self)
            self.tick+=1
            self.contacts={k:[f[0]*20,f[1]*20,f[2],np.array(f[3:])/f[0]]for k,f in self.contacts.items()if f[0]>1.e-7}
            for k in sorted(set(self.contacts)-self.old):
                d=self.contacts[k]
                self.f.emit(self,k,d[3],d[0],min(.012,d[0]*.0017),740 if 'tray'in k else 510.,sub=self.onset[k])
            self.old=set(self.contacts)
            self.weigh()
            self.f.diffuse(self);self.record();self.camera.capture(self)
    def press(self,goal,aim,n,action):
        # Interpolate only the bounded fixture setpoint at 240 Hz. Body
        # transforms always come back from PhysX, including the lag under load.
        self.active={'knife'};self.action=action
        start=self.hold['knife'][0]
        for i in range(n):
            u=(i+1)/n
            self.ramp=(self.hold['knife'][0],start+(goal-start)*u*u*(3-2*u),aim)
            self.step()
        self.ramp=None
    def multi(self,targets,n,action):
        self.active=set(targets);self.action=action
        start={k:(self.x[k],self.A[k],mats(A@self.A[k].T).as_rotvec())for k,(p,A)in targets.items()}
        for j in range(1,n+1):
            v=j/n;u=v*v*(3-2*v)
            for k,(p,A)in targets.items():
                initial,Q,r=start[k]
                self.hold[k]=(initial+u*(p-initial),rot(u*r)@Q)
            self.step()
    def move(self,k,p,n,name,A=I):
        self.multi({k:(np.array(p),A)},n,name)
    def free(self,k,n=4):
        self.hold.pop(k,None);self.active.discard(k)
        self.step(n)
    def close(self):
        self.traces.close();self.marks.close();self.report=None
        self.patches=None;self.bodies=None;self.sv=None
