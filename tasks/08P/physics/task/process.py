"""Control goals are force targets. All observed positions come back from PhysX."""
import math,time
import omni.physics.tensors as tensors
import carb
import numpy as np
import omni.physx
from pxr import Gf, PhysicsSchemaTools, UsdUtils
from scipy.spatial.transform import Rotation
from .geometry import *
from . import cutting, surface
from .contact import COM, INERTIA, PAD

DT=.05
H=1/240
class Task:
    def __init__(self,stage,assets,case):
        self.st=stage; self.a=assets; self.case=case
        self.sim=omni.physx.get_physx_simulation_interface()
        self.eng=omni.physx.get_physx_interface()
        self.sid=UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        self.eng.set_thread_count(0)
        self.sim.attach_stage(self.sid)
        self.paths=[b.path for b in assets.food]+[assets.knife]+[lid[0] for lid in assets.lids]+assets.baskets+assets.valves
        self.keys=[PhysicsSchemaTools.sdfPathToInt(p) for p in self.paths]
        self.n=len(assets.food); self.knife=self.n; self.lids=np.arange(self.n+1,self.n+3); self.baskets=self.lids+2; self.valves=self.baskets+2
        self.mass=np.array([b.m for b in assets.food]+[.361,.095,.095,.28,.28,.087,.087])
        self.inertia=np.array([[b.m*(b.r**2)*.45,b.m*(b.r**2*.25+b.h**2/3),b.m*(b.r**2*.25+b.h**2/3)] for b in assets.food]+[[.00020,.00053,.00076],[.00036,.00065,.001],[.00036,.00065,.001]]+[[.0015,.0015,.003]]*4)
        self.pos=np.array([b.init for b in assets.food]+[assets.park]+[l[1] for l in assets.lids]+[xyz(DIRTY,DECK),xyz(CLEAN,DECK),[-1.714,-.772,1.071],[.859,-1.78,1.071]])
        self.rot=np.tile([0.,0.,0.,1.],(len(self.paths),1))
        self.vel=np.zeros_like(self.pos); self.omega=self.vel.copy()
        self.active=np.zeros(len(self.paths),bool); self.goals=self.pos.copy()
        self.wantrot=Rotation.identity(len(self.paths)); self.t=0.; self.tick=0
        self.phase='reset'; self.frame=0; self.events=[]; self.vol=np.zeros(2); self.drained=np.zeros(2)
        self.wash_dose=np.zeros((self.n,2)); self.cuts_over_pair_soil=0
        self.jet=np.zeros(2); self.pool=np.zeros(2); self.basinT=np.array([21.6,21.6]); self.basketT=self.basinT.copy()
        self.ambient=21.6; self.waterT=15.2; self.removed=0.; self.dirty_s=0.; self.unwashed=0
        self.boardT=self.toolT=self.ambient
        self.boxT=np.full(2,self.ambient)
        self.tool_dirty=False
        self.board_key=PhysicsSchemaTools.sdfPathToInt(ROOT+"/BoardSupport")
        self.floor_keys=[PhysicsSchemaTools.sdfPathToInt(ROOT+f"/Box{s}/BaseSupport") for s in range(2)]
        self.food_indices={key:i for i,key in enumerate(self.keys[:self.n])}
        self.floor_impulse=np.zeros((2,self.n))
        self.contact_log=[]
        self.board_impulse=0.;self.hard_impulse=0.
        self.force_samples=[]
        self.last_knife_N=0.
        self.bottom=np.zeros(self.n)
        self.subscription=self.sim.subscribe_contact_report_events(self.contacts)
        self.clip=np.zeros((2,2)); self.seat_speed=np.zeros(2)
        self.slide_command=np.zeros((2,2),bool)
        self.hook_impulse=self.clip.copy()
        self.support_impulse=np.zeros(2)
        self.catch_ids={PhysicsSchemaTools.sdfPathToInt(c.catch):(s,j,PhysicsSchemaTools.sdfPathToInt(c.path))
                     for s,(_,_,clips) in enumerate(assets.lids) for j,c in enumerate(clips)}
        self.rim_ids={PhysicsSchemaTools.sdfPathToInt(ROOT+f"/Box{s}/{ax}wall{j}"):s
                     for s in range(2) for j in range(2) for ax in ('X','Y')}
        self.hardware=[[None,None],[None,None]]
        self.dirtytool=0; self.knifeN=0.; self.cut_peak=0.; self.impacts=[]; self.scrape=[]; self.loads={}; self.cuts=[]
        self.board=np.array([b.board for b in assets.food]); self.initial=self.pos[:self.n].copy()
        self.pack=np.empty_like(self.board); self.dest=[]; self.pack_angles=[]
        ordinal=[{},{}]
        for i,b in enumerate(assets.food):
            a=(b.idx if b.idx<2 else b.j)
            if b.idx<2: a=(b.idx+(b.j//5))%2
            lane=0 if b.idx<2 else 1; k=ordinal[a].get(lane,0); ordinal[a][lane]=k+1
            if lane==0: xy=BOX[a]+[-.103+.055*b.idx+.007*np.sin(2.21*i),-.076+.038*(b.j%5)]
            else: xy=BOX[a]+[.028+.041*(k%3)+.005*np.cos(i*1.95),-.069+.046*(k//3)+.006*np.sin(i*2.58)]
            self.dest.append(a)
            self.pack[i]=xyz(xy,TABLE+.006+b.h)
            # Rest both cucumber heels on their cut face. Show tomato chambers.
            self.pack_angles.append(-90 if (b.j!=0 if b.idx<2 else b.j==0) else 90)
        self.packrot=Rotation.from_rotvec(np.outer(np.deg2rad(self.pack_angles),[0.,1.,0.]))
        self.packrot=Rotation.from_rotvec(np.outer(.94*np.sin(np.arange(self.n)*1.83),[0.,0.,1.]))*self.packrot
        self.initial_mass=float(self.mass[:self.n].sum())
        for bond in assets.bonds:
            bond.i=next(i for i,b in enumerate(assets.food) if b is bond.a)
            bond.nicked=False
            surface.prepare(bond)
        self.inertia[self.knife]=INERTIA
        self.left=np.array([b.i for b in assets.bonds])
        self.ends_left=np.array([[b.a.h] for b in assets.bonds])
        self.ends_right=np.array([[b.b.h] for b in assets.bonds])
        self.local_com=np.array([b.centroid for b in assets.food])
        self.steel_log=[];self.wedges=[];self.offcentre=[];self.nicks=[];self.substeps=12
        self.guide=False
        self.peak_stock=0.; self.step_force=None
        # One row per physical body, including both valves. Check the
        # tensor order and origins against native per-actor queries.
        self.sv=tensors.create_simulation_view('numpy',self.sid)
        self.bodies=self.sv.create_rigid_body_view(self.paths)
        native=list(self.bodies.prim_paths)
        if len(native)!=len(self.paths) or set(native)!=set(self.paths):
            raise RuntimeError(('PhysX body set',native,self.paths))
        self.rows=np.array([native.index(path) for path in self.paths],np.uint32)
        self.fbuf=np.zeros_like(self.pos,dtype='f')
        self.pbuf=np.zeros_like(self.fbuf)
        self.hull_sizes=np.array([len(b.hull) for b in assets.food])
        self.hull_start=np.r_[0,np.cumsum(self.hull_sizes)[:-1]]
        self.hulls=np.vstack([b.hull for b in assets.food])
        self.hull_rows=np.repeat(np.arange(self.n),self.hull_sizes)
        self.stock_span=np.array([[b.h,b.r,b.r] for b in assets.food])
        self.floors=np.array([xyz(xy,TABLE) for xy in BOX])
        self.centres=np.array([xyz(xy,TABLE+RIM) for xy in BOX])
        self.corners=np.array([[x,y,0] for x in (-HALF[0]+.007,HALF[0]-.007) for y in (-HALF[1]+.007,HALF[1]-.007)])
        pose=self.transforms()
        for i,path in enumerate(self.paths):
            raw=self.eng.get_rigidbody_transformation(path)
            if not raw.get('ret_val') or np.max(abs(np.array(list(raw['position']))-pose[i,:3]))>1.e-6:
                raise RuntimeError(('Native body transform mismatch',path))
            q=np.array(list(raw['rotation']))
            if abs(abs(q@pose[i,3:])-1)>1.e-5:raise RuntimeError(('Native quaternion mismatch',path))
        print('PHYSX_BODIES',len(native),len(self.a.bonds),flush=True)
    def transforms(self):
        return self.bodies.get_transforms()[self.rows]
    def push(self,indices,force,point):
        rows=self.rows[indices]
        self.fbuf[rows]=force;self.pbuf[rows]=point
        self.bodies.apply_forces_and_torques_at_position(self.fbuf,None,self.pbuf,rows,True)
    def contacts(self,headers,data):
        # Report every tool contact, including food, rail and hard stops.
        for header in headers:
            for collider,other in ((header.collider0,header.actor1),(header.collider1,header.actor0)):
                if collider in self.catch_ids:
                    s,j,key=self.catch_ids[collider]
                    if other==key:
                        start=header.contact_data_offset
                        self.hook_impulse[s,j]+=sum(abs(float(data[q].impulse[2]))
                            for q in range(start,start+header.num_contact_data))
                if collider in self.rim_ids:
                    s=self.rim_ids[collider]
                    if other==self.keys[self.lids[s]]:
                        start=header.contact_data_offset
                        self.support_impulse[s]+=sum(abs(float(data[q].impulse[2]))
                            for q in range(start,start+header.num_contact_data))
                if collider in self.floor_keys and other in self.food_indices:
                    first=header.contact_data_offset
                    self.floor_impulse[self.floor_keys.index(collider),self.food_indices[other]]+=sum(
                        abs(float(data[j].impulse[2])) for j in range(first,first+header.num_contact_data))
            if self.keys[self.knife] not in (header.actor0,header.actor1):continue
            board=self.board_key in (header.collider0,header.collider1)
            if not board:
                other=header.actor1 if header.actor0==self.keys[self.knife] else header.actor0
                n=self.keys.index(other) if other in self.keys else -1
            first=header.contact_data_offset
            for j in range(first,first+header.num_contact_data):
                point=data[j]
                if not board:
                    self.hard_impulse+=abs(float(point.impulse[2]))
                    self.steel_log.append([self.sub_index,n,int(header.collider0),int(header.collider1),
                                           *map(float,point.position),*map(float,point.impulse)])
                    continue
                impulse=abs(float(point.impulse[2]))
                if impulse<=0:continue
                self.board_impulse+=impulse
                self.contact_log.append([self.sub_index,*map(float,point.position),impulse])
    def support(self):
        # Lowest hull vertex in basket coordinates, relative to the wire bed.
        j=self.baskets[1]
        up=self.R[j].apply([0.,0.,1.])
        z=(self.pos[:self.n]-self.pos[j])@up
        local_up=self.R[:self.n].inv().apply(up)
        self.bottom=z+np.minimum.reduceat(np.einsum('ij,ij->i',self.hulls,local_up[self.hull_rows]),self.hull_start)
        supported=self.inside_basket(1)&(np.abs(self.bottom)<.0015)&(np.abs(self.vel[:self.n]@up)<.025)
        return float(self.mass[:self.n]@supported*1000)
    def read(self,h):
        old=self.pos.copy()
        prior=self.R if hasattr(self,'R') else Rotation.from_quat(self.rot)
        pose=self.transforms()
        self.pos[:]=pose[:,:3];self.rot[:]=pose[:,3:]
        self.vel=(self.pos-old)/h
        self.R=Rotation.from_quat(self.rot)
        self.axes=self.R.as_matrix()
        self.omega=(self.R*prior.inv()).as_rotvec()/h
    def force(self,i,f,at):
        self.sim.apply_force_at_pos(self.sid,self.keys[i],carb.Float3(*f),carb.Float3(*at),"Force")
    def enter(self,name):
        self.phase=name; self.frame=0
        self.start=self.pos.copy(); self.events.append([self.tick,name])
        self.loads={}; self.active[:]=False
    def move(self,indices,destination,frames,rot=None):
        ids=np.atleast_1d(indices)
        u=min(1.,(self.frame+1)/max(frames,1))
        u=u*u*(3-2*u)
        self.active[ids]=True
        self.goals[ids]=self.start[ids]+(destination-self.start[ids])*u
        self.wantrot[ids]=rot if rot is not None else Rotation.identity(len(ids))
    def taps(self,a=0,b=0):
        for drive,target in zip(self.a.drives,(a,b)):
            drive.GetTargetPositionAttr().Set(-58.*target)
    def inside_basket(self,i):
        delta=self.pos[:self.n]-self.pos[self.baskets[i]]
        return (np.abs(delta[:,0])<.148)&(np.abs(delta[:,1])<.146)&(delta[:,2]>-.002)&(delta[:,2]<.068)
    def hydrology(self):
        self.boxes()
        yaw=self.R[self.valves].as_rotvec()[:,2]
        self.jet=np.clip(-yaw/np.deg2rad(58),0,1)*101
        for s,xy in enumerate((DIRTY,CLEAN)):
            inflow=self.jet[s]*DT
            self.vol[s]+=inflow
            p=self.pos[:self.n]
            delta=(p[:,:2]-xy)/[.149,.139]
            hit=(p[:,2]<1.119)&(p[:,2]>.707)&(np.abs(delta).max(axis=1)<1)
            area=np.array([b.r*min(b.h,b.r)*4 for b in self.a.food])
            capture=area*self.a.streams[s].sample(self,s)*hit
            capture/=max(1.,float(capture.sum()))
            self.drained[s]+=inflow*(1-min(1.,sum(capture)))
            gain=self.waterT-self.basinT[s]
            self.basinT[s]+=gain*(1-np.exp(-inflow/720))
            self.basketT[s]+=(self.waterT-self.basketT[s])*(1-np.exp(-inflow/410))
            for i,b in enumerate(self.a.food):
                ml=inflow*capture[i]
                if ml<=0: continue
                self.wash_dose[i,s]+=ml
                shed=b.soil*(1-np.exp(-ml/(.34+32*b.m)))
                b.soil-=shed; self.removed+=shed
                b.film+=ml
                b.skin+=(self.waterT-b.skin)*(1-np.exp(-ml/(.32+21*b.m)))
        both=[self.inside_basket(i) for i in range(2)]
        self.peak_stock=max(self.peak_stock,1000*np.sum(self.mass[:self.n]*both[1]))
        self.support_g=self.support()
        for i,b in enumerate(self.a.food):
            leak=b.film*(1-np.exp(-DT*(2.1 if b.film>.025 else .19)))
            b.film-=leak
            for s in range(2):
                if both[s][i]: self.drained[s]+=leak
                elif self.in_box(i,s): self.pool[s]+=leak
            coreflux=(b.core-b.skin)*DT*.037
            b.skin+=coreflux+(self.ambient-b.skin)*DT*.003
            b.core-=coreflux*.24
            # The two cut surfaces conduct from the adjoining core. Only
            # fractured interfaces exchange with the room.
            b.sectionT[b.exposed==0]=b.core
            b.sectionT+=DT*(.062*(b.core-b.sectionT)+.009*b.exposed*(self.ambient-b.sectionT))
            if np.all(np.abs(self.pos[i,:2]-[.219,-2.348])<[.28,.30]) and abs(self.pos[i,2]-BOARD-PAD-b.r)<.002:
                heat=.11*DT*(self.boardT-b.skin)
                b.skin+=heat/(b.m*760.)
                self.boardT-=heat/510.
            for s in range(2):
                if self.in_box(i,s):
                    heat=.08*DT*(self.boxT[s]-b.skin)
                    b.skin+=heat/(b.m*760.)
                    self.boxT[s]-=heat/137.
        if np.linalg.norm(self.pos[self.baskets[0],:2]-CLEAN)<.19:self.dirty_s+=DT
    def in_box(self,i,s):
        return self.boxed[s,i]
    def boxes(self):
        d=self.pos[None,:self.n]-self.floors[:,None]
        self.boxed=np.all(abs(d[:,:,:2])<HALF-.004,axis=2)&(d[:,:,2]>.001)&(d[:,:,2]<RIM)
    def lid_state(self,s):
        i=self.lids[s]; d=self.pos[i]-self.centres[s]
        heights=self.corners@self.axes[i,2]+d[2]
        return d,heights
    def trap(self,s):
        d=self.pos[:self.n]-self.centres[s]
        span=(np.abs(self.axes[:self.n])@self.stock_span[:,:,None])[:,:,0]
        over=np.any(np.abs(np.abs(d[:,:2])-HALF)<span[:,:2]+.001,axis=1)
        inside=np.all(np.abs(d[:,:2])<HALF+span[:,:2],axis=1)
        hits=(np.abs(d[:,2])<span[:,2]+.002)&over&inside
        return [self.a.food[i].path for i in np.flatnonzero(hits)]
    def clips_step(self,h):
        # The servo only slides along the guide. PhysX carries all contact
        # reactions, including any obstructed approach or subsequent lift.
        for s,i in enumerate(self.lids):
            d,heights=self.lid_state(s)
            if np.max(np.abs(d[:2]))>.001 or abs(self.axes[i,1,0])>.006:continue
            for j,c in enumerate(self.a.lids[s][2]):
                if not self.slide_command[s,j] and max(abs(heights[2*j:2*j+2]))<.00024:
                    self.slide_command[s,j]=True
                    c.drive.GetTargetPositionAttr().Set(-c.side*STROKE)

    def read_clips(self):
        for s,i in enumerate(self.lids):
            for j,c in enumerate(self.a.lids[s][2]):
                d=self.eng.get_rigidbody_transformation(c.path)
                if not d.get("ret_val"): raise RuntimeError("Missing slider "+c.path)
                p=np.array(list(d['position']))
                q=list(d['rotation'])
                R=Rotation.from_quat(q).as_matrix()
                u=c.side
                travel=GUIDE-u*float(self.axes[i,:,0]@(p-self.pos[i]))
                self.clip[s,j]=travel
                # Project the moving hook and stem in the fixed catch frame.
                rel=p-self.centres[s]
                def bounds(spec):
                    a,b,w,lo,hi=spec
                    mid=rel+R@[u*(a+b)/2,0,(lo+hi)/2]
                    mid[0]*=u
                    ext=abs(R)@[(b-a)/2,w,(hi-lo)/2]
                    return mid-ext,mid+ext
                low,high=bounds(TOE)
                post,_=bounds((-.002,.002,.017,TOE[4],.0015))
                a,b,w,z,_=SHOULDER
                xlap=float(min(b,high[0])-max(a,low[0]))
                ylap=float(min(w,high[1])-max(-w,low[1]))
                gap=float(z-high[2])
                wall=float(low[0]-HALF[0]-.001)
                post_gap=float(post[0]-b)
                engaged=bool(travel>=.0045 and xlap>=.0015 and ylap>=.028
                             and -.00002<=gap<.00085 and wall>=0 and post_gap>=0)
                self.hardware[s][j]=dict(body=c.path,position_m=p.tolist(),q_xyzw=q,
                  target_m=abs(float(c.drive.GetTargetPositionAttr().Get())),measured_m=travel,
                  shoulder_overlap_m=xlap,width_overlap_m=ylap,bearing_gap_m=gap,
                  wall_clearance_m=wall,stem_clearance_m=post_gap,
                  hook_bottom_above_table_m=float(low[2]+RIM),
                  abs_vertical_impulse_Ns=float(self.hook_impulse[s,j]),engaged=engaged)
    def tissue(self,h):
        i=self.knife
        blade=self.pos[i]; r=self.R[i]
        if np.all(np.abs(blade[:2]-DIRTY)<[.226,.196]) and blade[2]<1.12:self.tool_dirty=True
        self.knifeN=0.
        if self.active[i] and blade[2]<BOARD+.051:
            cutting.solve(self,h)
    def substep(self,h,first):
        if first:self.impacts=[]; self.scrape=[]; self.tick_load={}; self.last_knife_N=0.
        current=time.monotonic_ns()
        ids=self.indices
        if len(ids):
            delta=self.goals[ids]-self.pos[ids]
            acc=delta*850-self.vel[ids]*50+[0,0,9.81]
            if self.guide:
                # Bounded support on the board. Soft lateral restraint allows
                # wedge opening. The grip has no prescribed opening displacement.
                acc[:-1,0]=delta[:-1,0]*390-self.vel[ids[:-1],0]*35
                acc[-1]=delta[-1]*2750-self.vel[self.knife]*94+[0,0,9.81]
            f=self.mass[ids,None]*acc
            bounds=np.minimum(24,self.mass[ids]*68)
            f*=np.minimum(1,bounds/np.maximum(1e-9,np.linalg.norm(f,axis=1)))[:,None]
            error=(self.wantrot[ids]*self.R[ids].inv()).as_rotvec()
            tau=self.inertia[ids]*(error*530-self.omega[ids]*35)
            lever=np.where(ids[:,None]<self.n,.012,.045)
            cap=self.mass[ids]*lever[:,0]*19
            application=self.pos[ids].copy()
            if self.phase.startswith(("lift_order_","divide_order_","place_order_")):
                application+=np.einsum("nij,nj->ni",self.axes[ids],self.local_com[ids])
            if self.guide:
                spring,damp=(18500,209) if self.substeps>12 else (7300,93)
                tau[:-1]=self.inertia[ids[:-1]]*(error[:-1]*spring-self.omega[ids[:-1]]*damp)
                tau[-1]=self.inertia[self.knife]*(error[-1]*3600-self.omega[self.knife]*104)
                cap[:-1]*=4
                cap[-1]=.62
                application[:-1]+=np.einsum("nij,nj->ni",self.axes[:self.n],self.local_com)
                application[-1]+=self.axes[self.knife]@COM
            tau*=np.minimum(1,cap/np.maximum(1e-12,np.linalg.norm(tau,axis=1)))[:,None]
            # Same bounded pair of opposing forces, computed for all grips at once.
            magnitude=np.linalg.norm(tau,axis=1)
            axes=np.eye(3)[np.argmin(abs(tau),axis=1)]
            arms=np.cross(tau,axes)
            arms*=lever/np.maximum(1e-12,np.linalg.norm(arms,axis=1,keepdims=True))
            couples=np.cross(tau,arms)/(2*lever**2)
            # Apply the same three world point loads per grip. Preserve
            # the contact solver's individual force orders in each row.
            self.push(ids,f,application)
            mask=magnitude>1e-8
            if mask.any():
                group=ids[mask]
                self.push(group,couples[mask],(application+arms)[mask])
                self.push(group,-couples[mask],(application-arms)[mask])
            self.peak=np.maximum(self.peak,np.linalg.norm(f,axis=1))
            self.work+=(np.einsum('ij,ij->i',f,self.vel[ids])+np.einsum('ij,ij->i',tau,self.omega[ids]))*h
            if self.sub_index+1==self.substeps:
                # Original observations retain the final vector and sum
                # work and peak load over every substep of this control.
                self.tick_load={self.paths[i]:dict(centre=application[j].tolist(),force_N=f[j].tolist(),
                    torque_Nm=tau[j].tolist(),peak_N=float(self.peak[j]),work_J=float(self.work[j]),
                    force_limit_N=float(bounds[j]),torque_limit_Nm=float(cap[j])) for j,i in enumerate(ids)}
        tf=time.monotonic_ns()
        self.fixture_ns+=tf-current
        self.tissue(h)
        self.cut_ns+=time.monotonic_ns()-tf
        self.clips_step(h)
        for s,i in enumerate(self.lids):
            _,hs=self.lid_state(s)
            if np.max(abs(hs))<.0012 and self.seat_speed[s]<-.012:
                self.impacts.append((self.pos[i].copy(),.5*self.mass[i]*self.seat_speed[s]**2,"lid",self.t-self.tick*DT))
            self.seat_speed[s]=self.vel[i,2]
        i=self.knife
        vz=self.vel[i,2]
        self.board_impulse=0.;self.hard_impulse=0.
        ts=time.monotonic_ns()
        self.sim.simulate(h,self.t); self.sim.fetch_results();self.t+=h;self.read(h)
        self.sim_ns+=time.monotonic_ns()-ts
        if self.active[i]:
            self.knifeN+=self.hard_impulse/h
            load=float(f[self.knife_offset,2])
            # Independent quasi-static balance only on a stationary seated
            # edge. No peak hold or extrapolation over unsupported substeps.
            seated=(abs(self.pos[i,2]-BOARD)<.00008 and max(abs(vz),abs(self.vel[i,2]))<.0006
                    and np.all(abs(self.pos[i,:2]-[.219,-2.348])<[.225,.254]))
            static=max(0.,self.mass[i]*9.81-load-self.knifeN) if seated else 0.
            direct=self.board_impulse/h
            board=direct if direct>0 else static
            self.force_samples.append([self.knifeN,direct,static,load,self.pos[i,2],self.vel[i,2]])
            self.last_knife_N+=(self.knifeN+board)*h/DT
            if direct>0 and vz<-.02:
                self.impacts.append((self.pos[i].copy(),.5*self.mass[i]*vz*vz,"board",self.sub_index*h))
    def advance(self):
        self.contact_log=[];self.steel_log=[];self.force_samples=[];self.wedges=[];self.offcentre=[]
        self.floor_impulse.fill(0)
        self.hook_impulse.fill(0)
        self.support_impulse.fill(0)
        self.guide=bool(self.active[self.knife] and self.active[:self.n].all())
        near=self.guide and min(self.pos[self.knife,2],self.goals[self.knife,2])<BOARD+.042
        # Restore the verified near-blade integration rate for compliant contact.
        self.substeps=12 if near else 6
        self.indices=np.flatnonzero(self.active)
        self.knife_offset=int(np.searchsorted(self.indices,self.knife))
        self.sim_ns=self.cut_ns=self.fixture_ns=0
        self.work=np.zeros(len(self.indices));self.peak=self.work.copy()
        for k in range(self.substeps):
            self.sub_index=k
            self.substep(DT/self.substeps,k==0)
        # All fields use the completed control tick.
        self.hydrology();self.tick+=1;self.frame+=1
    def observe(self):
        self.boxes()
        self.read_clips()
        count=[];trapped=[];gaps=[];beds=[]
        for s in range(2):
            c={'round':0,'half':0,'heel':0}
            bed=[]
            for i in map(int,np.flatnonzero(self.boxed[s])):
                b=self.a.food[i]
                if all(not bond.intact for bond in self.a.bonds if bond.a is b or bond.b is b):
                    local=b.hull@self.axes[i].T+self.pos[i]-self.floors[s]
                    x,y,z=local.T
                    clearance=float(min(HALF[0]-.004-abs(x).max(),HALF[1]-.004-abs(y).max()))
                    gap=float(z.min()-.005)
                    headroom=float(RIM-z.max())
                    # Sleep can suppress callbacks. Require a settled, unheld
                    # hull on the actual floor and inside all four walls.
                    supported=bool(not self.active[i] and abs(gap)<.0008 and clearance>=-.0003
                                   and headroom>0 and np.linalg.norm(self.vel[i])<.015)
                    bed.append(dict(piece=i,base_gap_m=gap,wall_m=clearance,lid_m=headroom,
                                    floor_impulse_Ns=float(self.floor_impulse[s,i]),supported=supported))
                    if supported:c[b.kind]+=1
            beds.append(bed)
            count.append(c);trapped.append(self.trap(s));gaps.append(self.lid_state(s)[1].tolist())
        return dict(tick=self.tick,t=self.t,phase=self.phase,case=self.case,dirty_rinse_ml=self.vol[0],clean_rinse_ml=self.vol[1],tap_ml_s=self.jet.tolist(),
            clean_basket_stock_g=1000*sum(self.mass[:self.n]*self.inside_basket(1)),max_clean_stock_g=self.peak_stock,drain_ml=self.drained[1],
            soil_g=sum(b.soil for b in self.a.food),removed_soil_g=self.removed,joined_cuts=sum(b.intact for b in self.a.bonds),
            halved_tomatoes=sum(not b.intact for b in self.a.bonds if b.idx>=2),knife_N=self.last_knife_N,knife_peak_N=self.cut_peak,
            solver_steps=self.substeps,wedges=self.wedges,hard_contacts=self.steel_log,
            knife_surface=cutting.inspect(self) if self.guide else None,
            fronts=[dict(left=b.i,attached=bool(b.joint.GetJointEnabledAttr().Get()),depth_m=b.depth,
                         ahead_m=b.remaining,area_m2=b.area,section_m2=b.total,
                         cut_rim_nodes=int(sum(b.sweep[surface.RIM]>=0)),max_rim_gap_m=b.last_gap,
                         uncut_rim_gap_m=getattr(b,'uncut_gap',0.),work_J=b.work) for b in self.a.bonds],
            offcentre=self.offcentre,knife_samples=self.force_samples,blade_board_contacts=self.contact_log,clean_bed_support_g=getattr(self,'support_g',0.),
            bed_gaps_m=self.bottom.tolist(),board_C=self.boardT,knife_C=self.toolT,box_C=self.boxT.tolist(),
            section_C=[b.sectionT.tolist() for b in self.a.food],open_faces=[b.opened.tolist() for b in self.a.food],
            dirty_basket_in_clean_s=self.dirty_s,dirty_tool_cuts=self.dirtytool,unwashed_cuts=self.unwashed,cuts_over_pair_soil=self.cuts_over_pair_soil,wash_dose_ml=self.wash_dose.tolist(),box_counts=count,
            box_support=beds,trapped=trapped,gasket_corner_gaps_m=gaps,clips=[sum(q['engaged'] for q in box) for box in self.hardware],clip_travel_m=self.clip.tolist(),
            latch_contacts=self.hardware,rim_abs_vertical_impulse_Ns=self.support_impulse.tolist(),
            box_pool_ml=self.pool.tolist(),balance_error_g=abs(self.initial_mass-self.mass[:self.n].sum())*1000,
            positions_m=self.pos.tolist(),q_xyzw=self.rot.tolist(),vel_m_s=self.vel.tolist(),fixture_loads=getattr(self,'tick_load',{}),
            skin_C=[b.skin for b in self.a.food],core_C=[b.core for b in self.a.food],film_ml=[b.film for b in self.a.food],
            soil_by_piece_g=[b.soil for b in self.a.food],basket_C=self.basketT.tolist(),basin_C=self.basinT.tolist())
