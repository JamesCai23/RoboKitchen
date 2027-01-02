"""Coupled mass, enthalpy and bending state. All free water belongs to one pan."""
import numpy as np
import linecontact,pickup,batch
from recipe import GLASS, PAN, PAN_R, PAN_FLOOR, PLATES, PASTA, BOARD, N_RODS, DOSES, BOWL_R, BOWL_H, TINE_X, TINE_Y, TINE_Z

def bounded(v,limit):
    return v*np.minimum(1.,np.asarray(limit)/np.maximum(1e-12,np.linalg.norm(v,axis=-1,keepdims=True)))

class Skillet:
    def __init__(self):
        self.rod_bath_J=0.;self.rod_wall_J=0.;self.rod_heat_J=0.
        self.pasta_ml=0.;self.covered=False
        self.metal=21.;self.bath=21.;self.lots={k:0. for k in DOSES}
        self.bound={k:0. for k in DOSES if k!="water"};self.displaced_ml=0.
        self.evaporated=0.;self.absorbed=0.;self.heat_clock=0.;self.boiling=0.;self.vapor_total=0.;self.mushroom_g=0.;self.last_vapor=0.
    @property
    def water(self):return max(0.,self.lots['water']-self.evaporated-self.absorbed-self.mushroom_g)
    @property
    def free(self):return self.water+sum(max(0.,self.lots[k]-v) for k,v in self.bound.items())
    @property
    def level(self):
        return PAN_FLOOR+(self.free+self.displaced_ml+self.pasta_ml)*1e-6/(np.pi*.106**2)
    def add(self,k,g):
        previous=self.free
        self.bath=(self.bath*previous+21*g)/max(.001,previous+g)
        self.lots[k]+=g
    def heat(self,dt,power,covered,food_j,bath_j):
        food_j+=self.rod_wall_J;bath_j+=self.rod_bath_J
        self.rod_heat_J+=self.rod_bath_J+self.rod_wall_J
        self.rod_wall_J=0.;self.rod_bath_J=0.;self.covered=covered
        self.heat_clock+=dt
        # Two finite thermal masses; exchange in substeps prevents overshoot.
        cap=410.;liquidcap=max(1.,self.free*3.9);exchange=0.
        if self.free>.01:
            exchange=(self.metal-self.bath)*min(80.,liquidcap/1.5)
            exchange*=dt
        self.metal+=(dt*(power-(self.metal-21)*4.2)-exchange-food_j)/cap
        self.bath+=(exchange-bath_j-dt*(self.bath-21)*(.45 if covered else 1.8))/liquidcap
        evap=min(self.water,max(0.,(self.bath-99.5)*liquidcap)/2260.)
        # Condensed vapour returns latent heat to the lid and the room.
        self.bath-=evap*2260./liquidcap
        self.vapor_total+=evap;self.boiling+=(evap/dt-self.boiling)*min(1.,dt/.8)
        self.last_vapor=evap
        self.evaporated+=evap*(.105 if covered else 1.)
        if self.free<.01:self.bath=21.

class Strands:
    def __init__(self):
        rng=np.random.default_rng(508)
        self.free_time=0.;self.parcels=None;self.pieces=0
        self.n=N_RODS;self.k=13; self.seg=.125/(self.k-1)
        self.x=np.zeros((self.n,2,self.k,3))
        i=np.arange(self.n);a=i*2.399963
        r=.0143*np.sqrt((i+.5)/self.n)
        self.x[...,0]=np.r_[np.linspace(-.125,0,self.k),np.linspace(0,.125,self.k)].reshape(2,self.k)
        self.x[...,1]=r[:,None,None]*np.cos(a)[:,None,None]
        self.x[...,2]=(.0145+r*np.sin(a))[:,None,None]
        self.x+=PASTA
        self.original=self.x.copy();self.v=np.zeros_like(self.x)
        self.link=np.ones(self.n,bool);self.core=np.full(self.x.shape[:-1],21.)
        self.skin=self.core.copy();self.u=np.zeros_like(self.core)
        self.film={k:np.zeros_like(self.u) for k in DOSES if k!="water"}
        self.sauce=np.zeros_like(self.u);self.mass=.160/self.u.size
        self.wet_time=np.zeros_like(self.u);self.wet=np.zeros_like(self.u,bool);self.snap=0;self.bend=0.;self.bending_moment=np.zeros(self.n);self.bending_N=np.zeros(self.n);self.gripN=0.;self.gripW=0.;self.contact=0.
        self.grip_at=None;self.contact_xyz=None;self.fracture_log=[]
        self.phase=rng.uniform(-np.pi,np.pi,(self.n,2,1))
        self.hold=None;self.hold_offset=None;self.anchor=None;self.cradle_sag=None
        self.fork_torque=np.zeros(3);self.catches=[];self.patch_data=[];self.hold_frac=np.empty(0);self.patch_limit=np.empty(0);self.fork_force=np.zeros(3);self.fork_gap=None;self.slips=0
        self.pulses=0.;self.in_cradle=True;self.last_therm=None
        self.heat_work=np.empty((6,self.u.size))
        self.heat_count=np.empty(2,np.int32)
        self.stick_dist=np.empty_like(self.u)
        self.drag=np.exp(-.0125*np.array([3.2,8.]))
    def therm(self,k,dt,air_only=False):
        bath=np.array([PAN[0],PAN[1],PAN_FLOOR,k.level,k.water,k.bath,k.metal,k.covered],float)
        names=('olive_oil','ketchup','consomme','salt','pepper')
        ledger=np.array([k.lots['water'],k.evaporated,k.absorbed,k.mushroom_g,
                         *(k.lots[key] for key in names),*(k.bound[key] for key in names),
                         sum(max(0.,k.lots[n]-v) for n,v in k.bound.items())],float)
        state=np.empty(6)
        args=(bath,self.x,self.u,self.skin,self.core,self.wet,self.wet_time,self.heat_work,
              self.heat_count,ledger,state,*(self.film[key] for key in names))
        assert self.u.size==4680 and all(a.flags.c_contiguous for a in args)
        assert self.wet.dtype==bool and self.heat_count.dtype==np.int32
        assert all(a.dtype==np.float64 for a in (*args[:5],*args[6:8],*args[9:]))
        batch.beam_heat(dt,self.mass,*batch.ptr(*args))
        if air_only:
            if self.wet.any() or np.any(state[1:]!=0):
                raise RuntimeError('off-pan coupling invariant failed')
            return state
        self.transfer_heat(k,state)
        if state[5]>0:
            concentration=np.clip(180/max(k.free,1.),.20,1.)
            gain=-np.expm1(-dt*concentration/110.)*state[5]/self.u.size
            batch.surface_gain(self.mass,gain,state[5],*batch.ptr(self.heat_work[5],ledger,self.sauce,*args[11:]))
            for name,value in zip(names,ledger[9:14]):k.bound[name]=value
    @staticmethod
    def transfer_heat(k,state):
        k.rod_bath_J+=float(state[3]);k.rod_wall_J+=float(state[4])
        k.absorbed-=float(state[0]);k.evaporated+=float(state[0])
        k.absorbed+=state[1];k.pasta_ml=float(state[2])
    def exchange(self,k,dt):
        self.therm(k,dt)
    def grab(self,pose):pickup.grab(self,pose)
    def drop(self):
        self.hold=None;self.hold_offset=None;self.fork_gap=None;self.fork_force[:]=0
        self.fork_torque[:]=0;self.hold_frac=np.empty(0);self.patch_limit=np.empty(0)
    def step(self,dt,process,k,transport,bend,sticks,stick_v,fork=None,service=None,defer_pan=False,ahead=None,partition=None):
        # Static equilibrium in the dry bundle cradle on the board,
        # before its first pickup. Support balances the entire issued load.
        if transport is not None:self.in_cradle=False
        if self.in_cradle:return
        x=self.x;v=self.v
        job=getattr(self,"concurrent",None)
        plated=job is not None and job.apply_heat(self,k,process)
        if partition is not None and partition.offpan:
            # Off-pan exchange is local. No detached shadow copy is needed.
            fields=(self.u,self.skin,self.core,self.wet,self.heat_work[2],*self.film.values())
            state=np.zeros(6)
            state[0]=batch.air_cooling(process,self.mass,*batch.ptr(*fields))
            partition.air=state
            plated=True
        if not plated:self.therm(k,process)
        wet=self.wet
        # Keep buoyancy before tool drag. During boiling, use the original
        # vector sin/cos and the original order of the two velocity updates.
        vector_drift=transport is not None or service is not None or (wet.any() and k.boiling>0)
        dry_grip=transport is not None and not wet.any()
        if dry_grip:
            v[...,2]-=9.81*dt
            v*=np.exp(-dt*3.2)
        elif vector_drift:
            assert dt==.0125 and x.flags.c_contiguous and v.flags.c_contiguous and wet.flags.c_contiguous
            batch.gravity(dt,*batch.ptr(x,v,wet,self.drag),PLATES[0,0]+.135,transport is None and not self.link.any())
        if wet.any() and k.boiling>0:
            buoy=np.clip(k.boiling/.16,0,1)*wet
            v[...,2]+=dt*buoy*(1.65+1.35*np.sin(self.phase+x[...,0]*215+13*k.heat_clock))
            v[...,0]+=dt*buoy*.45*np.cos(117*x[...,1]+k.heat_clock)
        self.gripN=0.;self.grip_at=None
        self.bending_N[:]=0.
        if transport is not None:
            # Two outer grips and central fulcrum. Lower the tips relative to the
            # middle until curvature fractures the still-dry bridging material.
            mask=np.zeros(x.shape[:-1],bool);mask[:,:,0]=True;mask[:,:,-1]=True
            target=self.original+transport
            target[:,0,0,2]-=bend;target[:,1,-1,2]-=bend
            target[:,0,-1,2]+=bend;target[:,1,0,2]+=bend
            # The two grips and fulcrum deflect a beam with I = pi*r^4/4.
            # Opposed grip error supplies transverse load. Common translation
            # cancels, so transporting an unbent bundle adds no bending moment.
            mid=(x[:,0,-1,2]+x[:,1,0,2])*.5
            ends=(x[:,0,0,2]+x[:,1,-1,2])*.5
            sag=mid-ends
            if self.cradle_sag is None:self.cradle_sag=sag.copy()
            # Separate common-mode carriage motion from the unilateral jaw.
            # A retracted jaw supplies zero transverse preload.
            stroke=max(0.,2*bend)
            compression=np.clip(stroke-(sag-self.cradle_sag),0.,stroke)
            self.bending_N=np.minimum(12.*compression,.60)*self.link
            self._pull(mask,target[mask],dt)
            self.gripN+=float(2*np.abs(self.bending_N).sum())
        if service is not None:
            ids,goals=service
            batch.pull(self,ids,goals,dt)
        # Motion of the chopstick tips imparts drag only while immersed.
        if plated and sticks[0]>PLATES[0,0]+.135+.009001:
            # All nodes are on the ceramic side, off the bath. Gravity
            # and damping are part of advance() there, also after release.
            self.contact=0
        elif dry_grip and (sticks[2]>x[...,2].max()+.009001 or sticks[2]<x[...,2].min()-.009001):
            self.contact=0
        elif vector_drift:
            sp,sv=np.ascontiguousarray(sticks,float),np.ascontiguousarray(stick_v,float)
            dist=self.stick_dist
            self.contact=batch.stick_distance(*batch.ptr(x,sp,dist))
            coupling=np.exp(-dist/.025)*wet if sticks[2]<k.level+.010 else None
            if self.contact or coupling is not None:
                batch.stir_drag(dt,*batch.ptr(x,v,sp,sv,dist),
                                None if coupling is None else coupling.ctypes.data,self.contact)
        else:
            assert dt==.0125
            sv=np.ascontiguousarray(stick_v,float)
            sp=np.ascontiguousarray(sticks,float)
            self.contact=batch.drift(dt,*batch.ptr(x,v,wet,sp,sv,self.drag),
                        PLATES[0,0]+.135,k.level,transport is None and not self.link.any(),wet.any().item())
        self.contact_xyz=sticks.tolist() if self.contact else None
        if transport is None and not self.link.any():
            self.snap=0
            patch=pickup.patches(self,fork)
            serving=np.min(x[...,0])<-.30 or service is not None or k.water<90.
            # A dry bundle lands under its own weight before drag from
            # water slows it. Resolve its release over 0.4 s at 0.78125 ms
            # per step instead of advancing >6 mm per contact detection.
            impact=self.free_time<.4-1e-9
            self.free_time+=dt
            self.pieces=16 if impact else (4 if serving else 2)
            job=getattr(self,'concurrent',None)
            if partition is not None:
                partition.submit(patch)
                return
            if ahead is not None and job is not None and job.future is not None:
                # Already launched from the true, post-fetch fork pose.
                if job.future[0] is not None:ahead()
                ahead=None
            if job is None or not job.join(self,patch,dt):
                if (defer_pan and job is not None and fork is None
                        and linecontact.backend in (linecontact.shared,linecontact.isolated)
                        and np.min(x[...,0])>.04 and not self.fork_force.any() and not self.fork_torque.any()):
                    job.launch_pan(self,patch,dt)
                    return
                linecontact.solve(self,dt,patch,self.pieces,9 if self.pieces==4 else 6,ahead=ahead)
            self.finish_projection(patch,fork,dt)
            return
        old=x.copy()
        x+=v*dt
        # Free ends stay stiff when dry. Hydrated material retains length and loses
        # resistance to bending, continuously, from the measured core water field.
        flex=np.clip(self.u.mean(axis=2)/1.43,0,1)
        chord=x[:,:, -1]-x[:,:,0]
        direction=chord/np.maximum(1e-8,np.linalg.norm(chord,axis=-1,keepdims=True))
        angle=np.arccos(np.clip((direction[:,0]*direction[:,1]).sum(axis=-1),-1,1))
        # Three-point centre-load moment and outer-fibre stress on intact rods.
        # The unloaded beam also carries its own distributed weight. With no
        # transverse fixture load the gravitational moment is below rupture.
        radius=.0009
        inertia=np.pi*radius**4/4
        self.bending_moment=.25*.25*self.bending_N
        stress=np.abs(self.bending_moment)*radius/inertia
        cracked=self.link&(stress>30e6)&(self.u.mean(axis=(1,2))<.12)
        if np.any(cracked):
            self.fracture_log.append(dict(ids=np.flatnonzero(cracked).tolist(),peak_outer_stress_Pa=float(stress[cracked].max()),
                transverse_load_N=float(np.abs(self.bending_N[cracked]).max()),at=x[cracked,0,-1].mean(axis=0).tolist()))
        self.snap=int(cracked.sum());self.link[cracked]=False;self.bend=float(angle.max())
        if not self.u.any() and self.n==180 and self.k==13:
            linecontact.dry_project(x.ctypes.data,self.link.ctypes.data,self.bending_N.ctypes.data,inertia)
        else:
            for j in range(3):
                delta=x[:,:,1:]-x[:,:,:-1];length=np.linalg.norm(delta,axis=3,keepdims=True)
                corr=.49*delta*(1-self.seg*(1+.035*flex[:,:,None,None])/np.maximum(1e-7,length))
                x[:,:,1:]-=corr;x[:,:,:-1]+=corr
                chord=x[:,:,-1]-x[:,:,0]
                direction=chord/np.maximum(1e-8,np.linalg.norm(chord,axis=-1,keepdims=True))
                line=x.mean(axis=2,keepdims=True)+direction[:,:,None,:]*np.linspace(-.0625,.0625,self.k)[None,None,:,None]
                x+=(line-x)*(.00012+.82*(1-flex)**4)[:,:,None,None]
                # Local elastic bending survives gelatinisation, axial alignment does not.
                lap=.5*(x[:,:,2:]+x[:,:,:-2])-x[:,:,1:-1]
                bendcorr=lap*(.035*flex[:,:,None,None])
                x[:,:,1:-1]+=bendcorr
                x[:,:,2:]-=.5*bendcorr;x[:,:,:-2]-=.5*bendcorr
                if not self.link.any():continue
                bridge=(x[:,1,0]-x[:,0,-1])*.5*self.link[:,None]
                x[:,0,-1]+=bridge;x[:,1,0]-=bridge
                mid=x[:,0,-1]-x[:,1,0]
                elbow=(x[:,0,-2]+x[:,1,1])/2-(x[:,0,-1]+x[:,1,0])/2
                x[:,0,-1]+=.48*elbow*self.link[:,None];x[:,1,0]+=.48*elbow*self.link[:,None]
            # Project an intact dry beam onto its axial and first elastic bending
            # modes. The least-squares axis and centre are free rigid degrees of
            # freedom. This prevents a stress-free hinge developing at the seam.
            if self.link.any():
                q=x[self.link];axis=q[:,1,-1]-q[:,0,0]
                axis/=np.maximum(1e-8,np.linalg.norm(axis,axis=1,keepdims=True))
                abscissa=np.r_[np.linspace(-.125,0,self.k),np.linspace(0,.125,self.k)].reshape(2,self.k)
                bendshape=1-(np.abs(abscissa)/.125)**2*(3-np.abs(abscissa)/.125)*.5
                defl=self.bending_N[self.link]*.25**3/(48*2.4e9*inertia)
                normal=np.broadcast_to([0.,0.,1.],axis.shape)-axis*axis[:,2:3]
                x[self.link]=(q.mean(axis=(1,2))[:,None,None,:]+axis[:,None,None,:]*abscissa[None,:,:,None]
                    +normal[:,None,None,:]*defl[:,None,None,None]*(bendshape-bendshape.mean())[None,:,:,None])
        # The rim is inactive at z >= floor+.044 and every other
        # support is strictly lower. Below this bound test all surfaces.
        if x[...,2].min()>=PAN_FLOOR+.044:
            v[:]=bounded((x-old)/dt,1.9)
            return
        delta=x[...,:2]-PAN[:2];r=np.linalg.norm(delta,axis=-1)
        h=x[...,2]-PAN_FLOOR
        # Sweep the node from its old height. A falling tip can span the
        # entire metal base in a single material step.
        inside=(r<.138)&((old[...,2]>=PAN_FLOOR-.001)|(h>-.008))
        # Sloping inner pan, rolling over its rim remains possible above the rim.
        hob=(x[...,0]>=GLASS[0])&(x[...,0]<=GLASS[1])&(x[...,1]>=GLASS[2])&(x[...,1]<=GLASS[3])
        floor=np.where(hob,GLASS[4],.889)+.0011
        floor=np.where(inside,PAN_FLOOR+.0012+.042*np.clip((r-.097)/.041,0,1)**1.7,floor)
        board=(np.abs(x[...,0]-BOARD[0])<.172)&(np.abs(x[...,1]-BOARD[1])<.12)
        floor=np.where(board,BOARD[2]+.0011,floor)
        for p in PLATES:
            rr=np.linalg.norm(x[...,:2]-p[:2],axis=-1)
            floor=np.where(rr<.106,p[2]+.0014+np.interp(rr,BOWL_R,BOWL_H),floor)
        # Continuous inner-side collision with the rolled rim. Radial velocity
        # cannot carry a submerged rod through a metal wall between substeps.
        oldr=np.linalg.norm(old[...,:2]-PAN[:2],axis=-1)
        wall=(oldr<.1385)&(old[...,2]>PAN_FLOOR-.005)&(x[...,2]<PAN_FLOOR+.044)
        radius=.097+.040*np.clip((x[...,2]-PAN_FLOOR)/.042,0,1)**(1/1.7)
        wall&=r>radius
        nxy=delta/np.maximum(r[...,None],1e-9)
        correction=np.maximum(0.,r-radius)*wall
        x[...,:2]-=correction[...,None]*nxy
        support=x[...,2]<floor
        x[...,2]=np.maximum(x[...,2],floor)

        v[:]=bounded((x-old)/dt,1.9)
        # Friction on the wetted sloping ceramic rim.
        for plate in PLATES:
            dp=x[...,:2]-plate[:2]
            rr=np.linalg.norm(dp,axis=-1)
            rim=(rr>.062)&(rr<.106)&support
            v[...,:2]-=dp*(rim*dt*6/np.maximum(.001,rr))[...,None]
        v[...,:2]*=np.where(support,.70,1.)[...,None]
        outward=np.maximum(0.,np.sum(v[...,:2]*nxy,axis=-1))
        v[...,:2]-=(wall*outward)[...,None]*nxy
        v[...,2]=np.where(support,np.minimum(v[...,2],.035),v[...,2])
    def projection_bend(self):
        x=self.x
        return float(np.max(np.arccos(np.clip(np.linalg.norm(x[:,:,-1]-x[:,:,0],axis=-1)/.13,0.,1.))))
    def finish_projection(self,patch,fork,dt,feedback=None,bend=None):
        pickup.react(self,patch,fork,dt,feedback)
        self.bend=self.projection_bend() if bend is None else bend
    def _pull(self,select,target,dt,flat=False):
        x=self.x.reshape(-1,3) if flat else self.x
        v=self.v.reshape(-1,3) if flat else self.v
        m=(self.mass*(1+self.u.ravel()[select,None])+sum(f.ravel()[select,None] for f in self.film.values())*.001) if flat else self.mass
        force=bounded(m*(2550*(target-x[select])-78*v[select]+[0,0,9.81]),m*140.)
        if len(force):
            self.grip_at=x[select].mean(axis=0).tolist()
            self.gripN+=float(np.linalg.norm(force,axis=-1).sum())
            self.gripW+=float(np.sum(force*v[select])*dt)
            v[select]+=dt*force/m
