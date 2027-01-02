"""Kinematic references feed saturated wrenches. Only native PhysX owns poses."""
from .process import *
from pxr import PhysicsSchemaTools,PhysxSchema,UsdLux
from .pairs import Pairs
import time
def prepare(stage):
    # Fixture the unused furnishings at their authored poses. The board,
    # pan, lid supports, counter panels and room collision shapes all stay.
    # None of the 23 /Glaze actors belongs to these spectator fixtures.
    fixtures=[]
    for p in stage.Traverse():
        if not str(p.GetPath()).startswith('/World/'):continue
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
            fixtures.append(str(p.GetPath()))
        if p.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(p).CreateJointEnabledAttr(False)
    print('ROOM_FIXTURES',fixtures,flush=True)
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.Scene):
            a=PhysxSchema.PhysxSceneAPI.Apply(p)
            a.CreateEnableGPUDynamicsAttr(False);a.CreateBroadphaseTypeAttr('MBP');a.CreateSolverTypeAttr('TGS')
    if not any(p.IsA(UsdPhysics.Scene)for p in stage.Traverse()):
        a=UsdPhysics.Scene.Define(stage,'/World/GlazeGravity')
        a.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));a.CreateGravityMagnitudeAttr(9.81)
    for p in stage.GetPrimAtPath('/Glaze').GetChildren():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
            api=PhysxSchema.PhysxRigidBodyAPI.Apply(p)
            api.CreateSleepThresholdAttr(0.)
            api.CreateSolverPositionIterationCountAttr(12)
            api.CreateSolverVelocityIterationCountAttr(3)
        for q in p.GetChildren():
            if q.HasAPI(UsdPhysics.CollisionAPI):
                PhysxSchema.PhysxCollisionAPI.Apply(q).CreateContactOffsetAttr(.00015)
    for i,(loc,dest)in enumerate([([.148,-.160,.498],ROOT),([-.185,.412,.489],P),([.054,1.114,.489],D),([-.234,1.515,.272],D)]):
        lamp=UsdLux.RectLight.Define(stage,f'/World/FoodLight{i}')
        lamp.CreateWidthAttr(.055 if i<3 else .019);lamp.CreateHeightAttr(.28 if i<3 else .152);lamp.CreateIntensityAttr(13400. if i<3 else 7150.)
        lamp.CreateColorAttr(Gf.Vec3f(1.,.955,.905))
        lamp.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(O+loc)),Gf.Vec3d(*(O+dest)),Gf.Vec3d(0.,1.,0.)).GetInverse())
def limit(v,m):
    n=np.linalg.norm(v)
    return v if n<=m else v*(m/n)
def cross(a,b):
    x,y,z=a;u,v,w=b
    return np.array([y*w-z*v,z*u-x*w,x*v-y*u])
def xyz(a):return np.array([a[0],a[1],a[2]],float)
ZERO=np.zeros(3);I=np.eye(3)
class Host:
    def __init__(self,stage,eng,sim,sid,out):
        self.meta=json.loads((WORK/'bodies.json').read_text())
        self.stage,self.eng,self.sim,self.sid=stage,eng,sim,sid
        self.paths={k:'/Glaze/'+k for k in self.meta}
        self.row={k:i for i,k in enumerate(self.paths)}
        self.regulator=None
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
        if np.max(np.abs(self.bodies.get_coms()[:,:3]))>1.e-7:raise RuntimeError('Expected COM origins')
        self.native_mass=self.bodies.get_masses().copy()
        self.native_I=self.bodies.get_inertias().copy()
        self.pending_mass=[]
        self.start={k:np.array(v['start'])for k,v in self.meta.items()}
        self.mass={k:v['mass']for k,v in self.meta.items()}
        self.J={k:np.array(v['J']) for k,v in self.meta.items()}
        self.table={};self.tick=0;self.err=None;self.focus='stock';self.action='start';self.sub=0
        self.x={};self.R={};self.v={};self.omega={};self.prev=None
        self.dt=.05/SUBSTEPS;self.time=0.;self.rate=1.;self.h=BodyEffects(self.meta)
        self.vertical={};self.changed=[]
        self.board_N=0.;self.edge_impulse=0.;self.down_N=0.
        self.track={};self.active=set()
        self.read()
        for k in [*FOODS,'knife','fork','peeler','spoon']:
            self.track[k]=(self.start[k],np.array(self.meta[k]['frame']))
        self.prev_contacts={};self.loads={};self.interactions=[];self.contacts={}
        self.contact_summary={}
        for k,path in self.paths.items():
            state=eng.get_rigidbody_transformation(path)
            if not state['ret_val'] or np.linalg.norm(xyz(state['position'])-O-self.x[k])>1.e-5:
                raise ArithmeticError('Invalid native rigid body '+path)
        if not np.allclose(self.native_mass[self.order,0],list(self.mass.values()),rtol=1.e-5):
            raise ArithmeticError('Mismatched native mass')
        self.pairs=None
        try:self.pairs=Pairs(self)
        except (ValueError,RuntimeError,TypeError,AttributeError,KeyError) as e:
            print('Native report readback',str(e),flush=True)
        self.out=out
        self.log=(out/'motion.jsonl').open('w',buffering=1)
        self.balance=(out/'balance.jsonl').open('w',buffering=1)
        self.signals=(out/'markers.jsonl').open('w',buffering=1)
        self.wall=0
    def read(self):
        self.raw=self.bodies.get_transforms()[self.order]
        x=self.raw[:,:3].astype(float)-O
        Q=Rot.from_quat(self.raw[:,3:].astype(float)).as_matrix()
        if self.prev is None:self.prev=(x,Q)
        old,A=self.prev
        w=Rot.from_matrix(Q@A.transpose(0,2,1),assume_valid=True).as_rotvec()/self.dt
        v=(x-old)/self.dt
        self.state=x,Q,v,w
        self.x=dict(zip(self.paths,x));self.R=dict(zip(self.paths,Q))
        self.v=dict(zip(self.paths,v));self.omega=dict(zip(self.paths,w));self.prev=x,Q
    def actor(self,i):
        if i not in self.table:
            path=str(PhysicsSchemaTools.intToSdfPath(i))
            self.table[i]=path.split('/')[2] if path.startswith('/Glaze/') else path.split('/')[-1]
        return self.table[i]
    def on_contact(self,headers,data):
        try:
            for h in headers:
                if not h.num_contact_data:continue
                a,b=self.actor(h.actor0),self.actor(h.actor1)
                if a not in self.paths and b not in self.paths:continue
                key='|'.join(sorted((a,b)))
                r=self.contacts.setdefault(key,[0.,0.,0.,0.,0.,0.])
                for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    p=data[j];n=p.impulse
                    impulse=math.sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2])
                    if impulse<1.e-9:continue
                    if key=='board|knife':self.edge_impulse+=abs(n[2])
                    r[0]+=impulse
                    r[5]+=abs(float(n[2]))
                    pos=p.position
                    r[1]+=impulse*(pos[0]-O[0]);r[2]+=impulse*(pos[1]-O[1]);r[3]+=impulse*(pos[2]-O[2])
                    r[4]=min(r[4],float(p.separation))
        except BaseException as e:self.err=e
    def apply(self):
        self.bodies.apply_forces_and_torques_at_position(
            self.force.astype('f'),self.tau.astype('f'),None,self.native_idx,True)
        self.force.fill(0.);self.tau.fill(0.)
    def load(self,k,F,source,tau=ZERO):
        # Sum forces and moments at the measured COM. A pair of opposed
        # off-centre forces in rake10 contributes just its original moment.
        self.force[self.ids[k]]+=F
        self.tau[self.ids[k]]+=tau
        pt=self.x[k]
        e=float(F@self.v[k]+tau@self.omega[k])*self.dt
        q=self.loads.setdefault(k+' '+source,[0.,0.,0.,0.,None])
        n=math.sqrt(F@F)
        if n>=q[0]:q[4]=[self.sub,pt.tolist(),F.tolist(),tau.tolist()]
        q[0]=max(q[0],n);q[1]=max(q[1],math.sqrt(tau@tau));q[2]+=e;q[3]+=n*self.dt
    def fixture_parameters(self):
        # These are command coefficients, never cached forces or poses.
        # Rebuild every 50 ms and immediately after any substep discharge.
        keys=list(self.track)
        rows=np.array([self.row[k] for k in keys],dtype=np.intp)
        targets,aim=zip(*self.track.values())
        where=np.asarray(targets);A=np.asarray(aim)
        supported=np.array([k in FOODS and p[2]<.05 and r[0,2]>.99 for k,p,r in zip(keys,where,A)])[:,None]
        rate=np.where(supported,115.,np.array([40. if k=='lid' else 64. if k=='knife' else 54. for k in keys])[:,None])
        m=np.asarray([self.mass[k] for k in keys])[:,None]
        J=np.asarray([self.J[k] for k in keys])
        gravity=np.where(supported,0.,9.81)*Z
        limit_f=np.minimum(16.,m*65.)
        limit_tau=np.minimum(.69,J.max(1,keepdims=True)*np.where(supported,11000,1600))
        return keys,rows,where,A,m,J,rate**2,1.72*rate,gravity,limit_f,limit_tau
    def regulate(self):
        fork=getattr(self,'fork_command',None)
        if fork:self.track['fork']=fork(self.sub)
        if self.sub==0 or self.regulator is None:self.regulator=self.fixture_parameters()
        keys,rows,where,A,m,J,gain,damping,gravity,limit_f,limit_tau=self.regulator
        # The fork alone has a continuously interpolated target at 320 Hz.
        if fork:
            i=keys.index('fork')
            where[i],A[i]=self.track['fork']
        x,Q,v,omega=(field[rows] for field in self.state)
        QT=Q.transpose(0,2,1)
        f=m*(gain*(where-x)-damping*v+gravity)
        alpha=gain*Rot.from_matrix(A@QT,assume_valid=True).as_rotvec()-damping*omega
        torque=np.einsum('ijk,ik->ij',Q,J*np.einsum('ijk,ik->ij',QT,alpha))
        for value,bound in [(f,limit_f),(torque,limit_tau)]:
            value*=np.minimum(1.,bound/np.maximum(1.e-20,np.linalg.norm(value,axis=1,keepdims=True)))
        for k,force,tau in zip(keys,f,torque):
            if k=='knife':self.down_N=9.81*self.mass[k]-force[2]
            self.load(k,force,'fixture' if k not in self.active else 'handling',tau)
        for j,c in enumerate(self.h.cut):
            if c>=1.:continue
            a,b=FOODS[j:j+2]
            dx=self.x[b]-self.x[a]-self.start[b]+self.start[a]
            f=limit((1.-c)*(159.*dx+.21*(self.v[b]-self.v[a])),.62)
            self.load(a,f,'tissue');self.load(b,-f,'tissue')
    def set_mass(self,k,m,j):
        self.regulator=None
        self.mass[k]=float(m)
        self.J[k]=j
        i=self.ids[k]
        self.native_mass[i,0]=m
        self.native_I[i].reshape(3,3)[[0,1,2],[0,1,2]]=j
        self.pending_mass.append(i)
    def commit_mass(self):
        if self.pending_mass:
            idx=np.asarray(self.pending_mass,np.uint32)
            self.bodies.set_masses(self.native_mass,idx)
            self.bodies.set_inertias(self.native_I,idx)
            self.pending_mass.clear()
    def discharge(self,k,kg,emitted):
        # Called on detachment, before actuator feedback and integration.
        self.set_mass(k,TARE[k]+kg,cup_inertia(k,kg))
        self.commit_mass()
        self.changed.append([self.sub,k,emitted*1000,kg*1000,
                             float(self.bodies.get_masses()[self.ids[k],0])*1000,self.J[k].tolist()])
    def weigh(self):
        # The native mass and inertia tensors feed the active scene at the next
        # substep. Use the very same mass and inertia in the force regulator.
        a=self.h
        masses=a.carried()
        dirty=np.flatnonzero(abs(masses-np.array([self.mass[k] for k in FOODS]))>1.e-10)
        deposited=a.film.dish.sum(axis=1)
        lid=self.meta['lid']['mass']+a.drops
        plate=self.meta['plate']['mass']+deposited.sum()
        wet_lid=abs(lid-self.mass['lid'])>1.e-12
        wet_plate=abs(plate-self.mass['plate'])>1.e-12
        if not (len(dirty) or wet_lid or wet_plate):return
        if wet_lid:
            self.set_mass('lid',lid,self.meta['lid']['J']+disk(a.drops,.099,.001))
        if wet_plate:
            # Each pinned print loads the porcelain, no longer the round.
            d=a.film.foot
            rr=(a.film.r*1.075)**2
            offset=(d*d).sum(1)[:,None]-d*d
            inertia=deposited@(offset+rr[:,None]*np.array([1.,1.,2.])/6.)
            self.set_mass('plate',plate,self.meta['plate']['J']+inertia)
        for i in dirty:
            k=FOODS[i]
            r=a.s[i].R
            bare=disk(a.mass[i],r,W)
            shell=disk(a.mass[i],r-a.s[i].skin,W)
            # Removing an annular shell reduces polar inertia faster
            # than total mass. Film apportioned over both faces and rim.
            u=min(1.,a.peel[i])
            j=a.peeled()[i]*((1-u)*bare+u*shell)/a.mass[i]
            rr=r-u*a.s[i].skin
            wall=a.film.cell[i,2].sum()
            faces=a.coat[i].sum()-wall
            j+=wall*np.array([rr*rr*.5+W*W/12]*2+[rr*rr])
            j+=faces*np.array([(rr*rr+W*W)/4]*2+[rr*rr*.5])
            self.set_mass(k,masses[i],j)
        self.commit_mass()
    def supports(self):
        def pair(a,b):
            return self.vertical.get('|'.join(sorted((a,b))),0.)
        actual=self.bodies.get_masses()
        doses={}
        for i,k in enumerate(DOSES):
            doses[k]=dict(remaining_g=1000*self.h.loads[i],tare_g=1000*TARE[k],
                native_g=1000*float(actual[self.ids[k],0]),
                gravity_N=self.mass[k]*9.81,board_N=pair('board',k),
                controlled=k in self.track,speed_m_s=float(np.linalg.norm(self.v[k])))
        return dict(cups=doses,lid_pan_N=pair('lid','pan'),lid_gravity_N=9.81*self.mass['lid'],
                    lid_g=1000*self.mass['lid'],lid_controlled='lid' in self.track,
                    pan_bulk_N=9.81*self.h.bath.sum(),plate_g=self.mass['plate']*1000,
                    z_contact_N=self.vertical)
    def mark(self,label):
        entry=dict(event=label,tick=self.tick,seconds=self.tick*.05,material=self.h.record(),tray=self.h.tray(self),positions={k:v.tolist() for k,v in self.x.items()},contacts=self.contact_summary,support=self.supports())
        self.signals.write(_native_json(entry)+'\n')
        print(label,self.tick,np.round([self.h.liquid_C,self.h.cells[:,4].min(),self.h.elapsed_low,self.h.bath[0]*1000],3).tolist(),flush=True)
    def solve(self,steps=1):
        for _ in range(steps):
            self.camera.begin(self)
            self.loads={};self.contacts={};self.interactions=[];self.h.audio=[]
            self.changed=[]
            self.h.spoon_samples.clear();self.h.tine_samples.clear()
            self.native_ns=0
            compare=self.pairs is not None and (self.tick==0 or self.tick%200==0)
            for self.sub in range(SUBSTEPS):
                self.edge_impulse=0.
                self.h.decant(self,self.dt)
                self.regulate()
                self.h.contacts(self,self.dt)
                self.apply()
                before=time.monotonic_ns()
                self.sim.simulate(self.dt,self.time);self.sim.fetch_results()
                self.native_ns+=time.monotonic_ns()-before
                if self.pairs is not None:
                    try:self.edge_impulse=self.pairs.sample()
                    except Exception as err:
                        if self.tick>0 or self.sub>0:raise
                        print('Native report fallback',repr(err),flush=True)
                        self.pairs=None
                if self.pairs is None or compare:
                    self.edge_impulse=0.
                    self.on_contact(*self.sim.get_contact_report()[:2])
                self.board_N=self.edge_impulse/self.dt
                if self.err:raise self.err
                self.time+=self.dt
                self.read()
            if self.pairs is not None:
                bulk=self.pairs.take()
                if compare:
                    def impulses(d):return {k:v[5] for k,v in d.items() if v[5]>1.e-7}
                    x,y=impulses(self.contacts),impulses(bulk)
                    if x and any(abs(x.get(k,0.)-y.get(k,0.))>1.e-5 for k in set(x)|set(y)):
                        print('Keeping native contact reports',x,y,flush=True)
                        self.pairs=None
                    elif self.tick==0:print('Bulk contact load check',x,y,flush=True)
                if self.pairs is not None:self.contacts=bulk
            self.tick+=1
            self.solved_ns=time.monotonic_ns()
            self.contact_summary={};self.vertical={}
            for key,v in self.contacts.items():
                if v[0]<=1.e-7:continue
                self.vertical[key]=v[5]/.05
                point=np.array(v[1:4])/v[0]
                self.contact_summary[key]=[v[0]*20,point.tolist(),v[4]]
                if key not in self.prev_contacts:
                    self.h.emit(self,key,point,v[0]*20,min(.004,.14*v[0]),355 if key=='board|knife' else 510 if 'lid' in key else 850.)
            self.prev_contacts=self.contact_summary
            if self.h.gas>1900 and self.h.bath[0]<.0037:
                self.h.gas=0.;self.rate=1.
            self.camera.start_pose(self)
            self.h.heat(self,.05*self.rate)
            if self.camera.expose(self):
                # Launch this tick's surface work while committing mass,
                # recording contacts and synthesizing the same PCM block.
                self.camera.geometry.prepare(self)
            if self.camera.early_pose is not None:
                self.camera.early_pose.result()
            self.weigh()
            if self.focus in ('stock','pour','cover','fork','served') or self.changed or (
                    self.focus=='simmer' and self.tick%20==0):
                m=self.h.record()
                self.balance.write(_native_json(dict(tick=self.tick,phase=self.focus,action=self.action,
                    discharged=self.changed,support=self.supports(),tray=self.h.tray(self),
                    lots={k:m[k] for k in ('shot_g','inflight_g','spill_g','bulk_g','coating_g',
                        'evaporation_g','lid_water_g','dish_runoff_g','mass_error_g')},
                    handling={k:v for k,v in self.loads.items() if k.split()[0] in (*DOSES,'lid')}))+'\n')
            if self.focus=='peel':
                for i,k in enumerate(FOODS):
                    if self.h.peel[i]>=.999 and i not in self.camera.geometry.falling:
                        self.camera.geometry.falling[i]=(self.time,self.x['peeler'].copy(),self.v[k].copy())
            self.camera.capture(self)
    def move(self,k,target,n,R=None,tag='move'):
        p=self.x[k].copy();Q=self.R[k].copy()
        self.action=tag;self.active={k}
        end=A=Q if R is None else R
        turning=Rot.from_matrix(end@Q.T,assume_valid=True).as_rotvec()
        target=np.array(target)
        for j in range(1,n+1):
            u=j/n;d=u*u*(3-2*u)
            self.track[k]=(p+(target-p)*d,Rot.from_rotvec(turning*d).as_matrix()@Q)
            self.solve()
    def release(self,k,n=4):
        self.track.pop(k,None);self.active.discard(k)
        self.solve(n)
    def park(self,k,n=12):
        self.move(k,self.start[k],n,I,'dock')
        self.active.discard(k)
    def finish(self):
        self.log.close();self.signals.close();self.balance.close()
        self.pairs=None;self.bodies=None;self.sv=None



def _native_json(x, **opts):
    import numpy as np
    def scalar(y):
        if isinstance(y, np.generic): return y.item()
        raise TypeError(type(y).__name__)
    return json.dumps(x, default=scalar, **opts)
