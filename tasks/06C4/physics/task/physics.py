import numpy as np
from scipy.optimize import linear_sum_assignment
from .spec import *
from .geometry import rotations
from .material import Tissue,Dressing
from . import kernels

def bound(f,limit):
    return f*min(1.,limit/max(np.linalg.norm(f),1e-12))

class Episode:
    def __init__(self,kitchen):
        import omni.physx
        import omni.physics.tensors as tensors
        import carb.settings
        from pxr import UsdUtils
        from .scene import BODY
        self.k=kitchen
        # fetch_results remains mandatory for each feedback substep. Avoid sending
        # intermediate transforms and velocities to USD/Hydra as well. The renderer
        # consumes one explicit PhysX update after the last substep of an exposure.
        settings=carb.settings.get_settings()
        import omni.physxfabric.bindings._physxFabric as fabric
        self.writebacks=('/physics/updateVelocitiesToUsd','/physics/updateToUsd',fabric.SETTING_FABRIC_ENABLED)
        self.settings=settings
        for path in self.writebacks:
            print('PHYSX_WRITEBACK',path,settings.get(path),'-> false',flush=True)
            settings.set_bool(path,False)
        self.sim=omni.physx.get_physx_simulation_interface()
        self.eng=omni.physx.get_physx_interface()
        self.sid=UsdUtils.StageCache.Get().Insert(kitchen.s).ToLongInt()
        self.sim.attach_stage(self.sid)
        self.sim.simulate(.00001,0.); self.sim.fetch_results()
        self.view=tensors.create_simulation_view('numpy',self.sid)
        self.b=self.view.create_rigid_body_view(BODY+'/*')
        self.initialize(kitchen)
        self.render_bodies=[kitchen.s.GetPrimAtPath(BODY+'/'+n) for n in self.names]
        self.contact_rows=None
        self.last_patches={}
        # Retain actual solver point/normal data alongside the loaded
        # footprint estimate. One filter per potential receiving body.
        self.pending_drive=None
        self.views=[]
        self.reaction_views=[]
        # Same contiguous buffers throughout the run. Bind their descriptors
        # once, as the native view already does for transform and force reads.
        self.force_desc=[self.b._frontend.get_tensor_desc(a) for a in (*self.applied,self.ids)]
        filters=[BODY+'/'+n for n in self.receivers]
        for pattern,num in [('muscle_*',12),('leaf_*',NLEAF)]:
            view=self.view.create_rigid_contact_view(BODY+'/'+pattern,filters,2048)
            paths=[str(p).rsplit('/',1)[-1] for p in view.sensor_paths]
            if len(paths)!=num or view.filter_count!=len(filters):
                raise RuntimeError('incomplete native contact view')
            self.views.append((view,paths))
            self.reaction_views.append((view,np.array([(NAMES+LEAVES).index(n) for n in paths],dtype=np.int64),
                                        paths.index(NAMES[10]) if NAMES[10] in paths else -1))

    def contacts(self):
        if self.contact_rows is not None:return self.contact_rows
        rows=[]
        for view,paths in getattr(self,'views',[]):
            # The last substep's reaction query already returned the points.
            # Use those live arrays only before another simulate, otherwise query.
            data=self.last_patches.get(id(view))
            if data is None:data=view.get_contact_data(DT/self.step_count)
            force,point,normal,gap,count,first=data
            for j,k in zip(*np.nonzero(count)):
                lo=int(first[j,k]); sl=slice(lo,lo+int(count[j,k]))
                rows.append(dict(sensor=paths[j],other=self.receivers[k],
                    force_N=force[sl].ravel().tolist(),point_m=point[sl].tolist(),
                    normal=normal[sl].tolist(),gap_m=gap[sl].ravel().tolist()))
        self.contact_rows=rows
        return rows

    def initialize(self,kitchen):
        self.read()
        self.names=list(kitchen.mass)
        home=np.stack([kitchen.initial[n] for n in self.names])
        cost=np.linalg.norm(home[:,None]-self.pos[None,:],axis=2)
        ids,order=linear_sum_assignment(cost)
        if len(order)!=len(home) or cost[ids,order].max()>.003:
            raise RuntimeError(f'PhysX body matching failed, {cost.shape}, offsets {cost[ids,order]}')
        self.idx=dict(zip(self.names,order))
        self.names=sorted(self.names,key=self.idx.get)
        self.ids=np.arange(len(order),dtype=np.uint32)
        self.forces=np.empty_like(self.pos)
        self.moments=np.empty_like(self.pos)
        self.applied=[np.empty(self.pos.shape,dtype=np.float32) for _ in range(3)]
        self.mass=np.array([kitchen.mass[n] for n in self.names])
        self.food=np.array([self.idx[n] for n in NAMES+LEAVES])
        self.heights=np.r_[np.repeat(HEIGHT/4,2),np.full(NLEAF,LEAF_HALF)]
        self.rad=np.r_[np.repeat(RADII,2),np.full(NLEAF,.020)]
        self.goal={n:kitchen.home[n].copy() for n in TOOLS+CUPS}
        self.angles={n:0. for n in ['spoon']+CUPS}
        self.held={}
        self.torques={}
        self.inertia=np.array([moment_factor(n) for n in self.names])*self.mass[:,None]
        self.hand=np.array([self.idx[n] for n in TOOLS+CUPS])
        self.arm_kp=np.array([500 if n in self.angles else 5000 for n in TOOLS+CUPS],float)[:,None]
        self.arm_kd=np.array([43 if n in self.angles else 110 for n in TOOLS+CUPS],float)[:,None]
        self.docked=True
        self.basket_payload=0.
        self.drop_trace=[]
        self.receivers=NAMES+LEAVES+['fork','basket','plate']
        self.bite_pairs=np.zeros(len(self.receivers))
        self.service_only=False
        self.jaw_rot={}
        self.route=[]
        self.bearing=np.zeros(len(NAMES+LEAVES))
        self.bearing_tick=False
        self.cut=np.zeros(6)
        self.work=np.zeros(6)
        self.prev_edge=-1.
        self.cut_id=None
        self.tissue=Tissue(); self.dress=Dressing()
        self.tick=0; self.time=0.; self.leaf_load=np.zeros(NLEAF)
        self.force_log={}; self.events=[]
        self.focus=BOARD.copy(); self.eye='detail'
        self.window=None; self.stage='reset'; self.active=None
        self.grip_load=0.; self.splash=0.; self.blade_power=0.; self.scrape=0.
        self.basket_temp=21.; self.knob=0.; self.power=0.
        self.last_support=np.zeros(len(self.food))
        self.contact_impulse=np.zeros_like(self.pos)
        self.opening=.026
        self.jaw_target=.026
        self.lift={}
        self.control={}
        self.validation=False
        self.passive_wait=False
        self.repair=False
        self.material_time=0.
        self.thermal_rate=1
        self.thermal_intervals=[]
        self.hot_control=None
        self.negatives={}
        self.support_samples=[]
        self.step_count=12
        self.goal_prev={n:v.copy() for n,v in self.goal.items()}
        self.fine_until=0
        self.first_wet=np.full(12,-1.)
        self.last_wet=np.full(12,-1.)
        self.first_chill=np.full(12,-1.)

    def read(self):
        tf=self.b.get_transforms()
        if not hasattr(self,'tf'):
            self.tf=np.empty_like(tf)
            self.pos=np.empty((len(tf),3))
            self.vel=np.empty((len(tf),6))
            self.prev_vel=np.empty_like(self.vel)
        self.tf[:]=tf
        self.pos[:]=tf[:,:3]
        self.vel,self.prev_vel=self.prev_vel,self.vel
        self.vel[:]=self.b.get_velocities()
        if not np.all(np.isfinite(self.pos)): raise FloatingPointError('nonfinite native transforms')

    def where(self,n): return self.pos[self.idx[n]].copy()

    def grip(self,names):
        if self.held or self.cut_id is not None:
            raise RuntimeError('occupied chopsticks or active knife')
        pt=self.where('sticks')
        offsets=np.array([self.where(n)-pt for n in names])
        muscle=names[0] in NAMES
        if muscle and any(self.cut[NAMES.index(n)//2]<1 for n in names):
            raise RuntimeError('cannot lift a bonded half')
        if (np.max(np.linalg.norm(offsets[:,:2],axis=1))>(.004 if muscle else .016)
                or np.max(abs(offsets[:,2]))>.009):
            raise RuntimeError(f'off-axis grasp {names}: {offsets}')
        # The two sides of the bite are closed on the measured material envelope.
        # A pair of cut slices is picked up across their common rim.
        radius=RADII[NAMES.index(names[0])//2]*.948 if muscle else .013
        span=radius+np.max(abs(offsets[:,1]))
        self.jaw_target=span-.00045
        for _ in range(8):
            if self.opening<=span:break
            yield
        if self.opening>span:raise RuntimeError('jaws have no contact')
        for n in names:
            self.held[n]=('sticks',self.where(n)-self.where('sticks'))
            self.jaw_rot[n]=self.tf[self.idx[n],3:7].astype(float)
        self.events.append(dict(tick=self.tick,grasp='sticks',bodies=list(names),half_gap_m=self.opening))

    def release(self):
        self.events.append(dict(tick=self.tick,release=list(self.held)))
        self.held.clear()
        self.jaw_rot.clear()
        self.fine_until=self.tick+8
        self.jaw_target=.026

    def move(self,tool,target,speed=.55,eps=.004):
        target=np.array(target,float)
        start=self.goal[tool].copy()
        d=target-start
        # Smoothly interpolated goals for long transfers in clear air. Leave
        # near-contact motions at the original approach and withdrawal speeds.
        if tool in ('sticks','spoon') and min(start[2],target[2])>=1.175:
            speed=max(speed,1.15 if self.held or self.dress.spoon.sum()>.01 else 1.5)
        elif tool=='sticks' and speed>=.40:
            speed=max(speed,.57 if self.held else .84)
        n=max(1,int(np.ceil(np.linalg.norm(d)*1.55/(speed*DT))))
        if tool=='basket':
            # Limit acceleration across the two loaded contact planes. Only
            # move laterally once clear of both the pan and its handles.
            transverse=np.linalg.norm(d[:2])>.005
            n=max(n,int(np.ceil(np.sqrt(6*np.linalg.norm(d)/(1.65 if transverse else 2.8))/DT)))
            if transverse and min(self.where(tool)[2],target[2])<1.13:
                raise RuntimeError('sweep below rim clearance')
        for t in np.arange(1,n+1)/n:
            self.goal[tool]=start+d*(t*t*(3-2*t))
            yield
        for _ in range(60):
            if np.linalg.norm(self.where(tool)-target)<eps:return
            yield
        raise RuntimeError(f'{tool} stalled in {self.stage}: {self.where(tool)} -> {target}')

    def mark(self,name,focus,eye='detail',record=0,delay=0):
        self.stage=name; self.focus=np.array(focus,float); self.eye=eye
        self.events.append(dict(tick=self.tick,stage=name))
        self.stage_start=self.tick
        if getattr(self,'continuous',False):
            if name=='reset':self.window=('continuous',self.tick+1,26000)
            if name=='released_service':self.window=('continuous',self.window[1],self.tick+24)
            record=0
        elif self.service_only:
            # One continuous clip. Close only after the released dwell.
            if name=='fork_insert':
                self.window=('fork_service',self.tick+1,self.tick+200)
            if name=='released_service':
                count=24+(self.tick+1-self.window[1])%2
                self.window=(*self.window[:2],self.tick+count)
            record=0
        elif self.repair:
            # Open on the inbound strokes (105: 16 and 20 controls before
            # the target actions). No motion, hold or feedback is added.
            record=0
            if name in ('fork_align','fork_approach'):
                key,offset={'fork_align':('fork_center',43),
                            'fork_approach':('fork_insert',26)}[name]
                if self.window and self.tick<self.window[2]:
                    raise RuntimeError('unfinished service window')
                self.window=(key,self.tick+offset,self.tick+256)
            elif name in ('fork_center','fork_insert','fork_lift'):
                key='fork_center' if name=='fork_center' else 'fork_insert'
                if not self.window or self.window[0]!=key or not self.window[1]<=self.tick<self.window[2]:
                    raise RuntimeError(('missing inbound stroke',name,self.tick,self.window))
                # Include withdrawal after opening the jaws and actual tine
                # load transfer after insertion. Leave the remainder runnable.
                if name!='fork_insert':
                    self.window=(key,self.window[1],self.tick+(44 if name=='fork_center' else 9))
        if record:
            if self.window and self.tick+1+delay<=self.window[2]:
                raise RuntimeError(('overlapping captures',name,self.tick,self.window))
            self.window=(name,self.tick+1+delay,self.tick+record+delay)
        print('STAGE',self.tick,name,flush=True)

    def fire(self,deg):
        # The Kit owner commits the drive between exposures before simulate.
        self.pending_drive=float(deg)

    def dressing_loads(self):
        # The fluid solver advances once per control. These loads are constant
        # until its next step, but position, reaction and work are not.
        d=self.dress
        loads=[]
        def add(n,value,label,limit):
            j=self.idx[n]
            val=bound(value,limit)
            log=[float(np.linalg.norm(val)),0.,0.,limit,self.pos[j].tolist()]
            self.force_log[label]=log
            loads.append((j,val,log))
        if d.on or d.spoon.sum() or self.stage.startswith(('dose_','pour_')):
            for n,q in d.on.items():
                momentum=d.landing.get(n,np.zeros(3))
                add(n,momentum/DT+[0.,0.,-.00981*q.sum()],'dressing / '+n,.65)
            for n,g in zip(CUPS+['spoon'],[*d.stock,d.spoon.sum()]):
                if g>0:add(n,np.array([0.,0.,-.00981*g]),'fill / '+n,.25)
        if d.puddle.any():
            add('plate',np.array([0.,0.,-.00981*d.puddle.sum()]),'pool / plate',.45)
        return loads

    def substep(self,H,frac,*,final=False):
        f=self.forces; tau=self.moments
        f.fill(0); tau.fill(0)
        blade=self.idx['blade']; basket=self.idx['basket']
        damage_power=0.
        self.opening+=max(-.085*H,min(self.jaw_target-self.opening,.085*H))
        def put(j,force,label,limit):
            val=bound(force,limit); f[j]+=val
            item=self.force_log.get(label)
            if item is None:item=self.force_log[label]=[0.,0.,0.,limit,self.pos[j].tolist()]
            item[0]=max(item[0],float(np.linalg.norm(val)))
            item[1]+=float(np.dot(val,self.vel[j,:3]))*H
            item[2]+=H
            return val
        def record_torque(j,moment,label,limit):
            item=self.torques.setdefault(label,[0.,0.,0.,limit])
            item[0]=max(item[0],float(np.linalg.norm(moment)))
            item[1]+=float(np.dot(moment,self.vel[j,3:]))*H
            item[2]+=H
        for n,(tool,off) in self.held.items():
            j,k=self.idx[n],self.idx[tool]
            displacement=self.pos[k]+off-self.pos[j]
            if np.linalg.norm(displacement)>.006:
                raise RuntimeError(f'grip lost {n} {displacement}')
            val=put(j,self.mass[j]*(2100*displacement+68*(self.vel[k,:3]-self.vel[j,:3])+[0,0,9.81]),
                    tool+' jaws / '+n,min(.82, max(.085,self.mass[j]*60)))
            f[k]-=val
            # Soft pinch only while jaws are closed. A narrow rim contact
            # cannot carry an unlimited moment. Tool feels the opposite couple.
            # Resist slip relative to the orientation captured by the jaws,
            # never relative to an upright target. Release removes this couple.
            from scipy.spatial.transform import Rotation
            slip=(Rotation.from_quat(self.tf[j,3:7])*Rotation.from_quat(self.jaw_rot[n]).inv()).as_rotvec()
            mx=min(.002,.009*max(.05,np.linalg.norm(val)))
            couple=bound(self.inertia[j]*(-1600*slip-57*self.vel[j,3:]),mx)
            tau[j]+=couple
            tau[k]-=couple+np.cross(off,val)
            record_torque(j,couple,'bite '+n,mx)
            self.grip_load=max(self.grip_load,np.linalg.norm(val))
        for i in (() if self.cut_id is None and self.cut.min()>=1 else range(6)):
            j,k=self.food[2*i:2*i+2]
            if self.cut[i]>=1 and self.cut_id!=i: continue
            rel=self.pos[k]-self.pos[j]-[0,0,HEIGHT[i]/2]
            if self.cut[i]<1:
                bond=put(k,-220*rel-1.1*(self.vel[k,:3]-self.vel[j,:3]),f'fibre bond {i}',2.2*(1-self.cut[i])+.002)
                f[j]-=bond
            if self.cut_id!=i: continue
            center=.5*(self.pos[j]+self.pos[k])
            # Support fingers counter the horizontal blade load against the board.
            for jj in (j,k):
                offset=self.k.home[self.names[jj]]-self.pos[jj]
                put(jj,np.r_[700*offset[:2]-6*self.vel[jj,:2],-.08],f'board stop {jj}',1.4)
            edge=self.pos[blade]
            dx=edge[0]-center[0]
            radius=RADII[i]*1.075
            in_plane=abs(edge[1]-center[1])<.006 and abs(edge[2]-center[2])<.002
            if in_plane and -radius<dx<radius+KNIFE_BACK:
                overlap=min(1.,(dx+radius)/.006,(radius+KNIFE_BACK-dx)/.006)
                # The spine parts the compliant cut planes, without assigning a pose.
                opening=.00105*overlap
                squeeze=max(0.,780*(opening-rel[2])-2.6*(self.vel[k,2]-self.vel[j,2]))
                spread=put(k,np.array([0.,0.,squeeze]),f'knife wedge {i}',1.05)
                f[j]-=spread
            if abs(dx)<=radius and in_plane and self.cut[i]<1:
                advance=max(0.,self.vel[blade,0]-.5*(self.vel[j,0]+self.vel[k,0]))*H
                chord=2*RADII[i]*.95*np.sqrt(max(0.,1-(dx/radius)**2))
                resistance=320*chord*.12
                reaction=put(blade,np.array([-resistance,0.,0.]),f'knife interface {i}',2.4)
                f[j]-=.5*reaction; f[k]-=.5*reaction
                energy=-reaction[0]*advance
                self.work[i]+=energy; damage_power=energy/H
                area=np.pi*radius*RADII[i]*.95
                self.cut[i]=min(1.,self.work[i]/(.92*320*.12*area))
        self.blade_power+=damage_power*H/DT
        # Lateral traction and all food support are native contacts. No
        # extra horizontal position springs, even on the upper halves.
        muscle_pos=self.pos[self.food[:12]]
        # During passive waits the material clock subcycles; mechanics, including
        # buoyancy and supports, still integrates every substep.
        material_dt=H*self.thermal_rate
        n_heat=max(1,int(np.ceil(material_dt/.025)))
        for _ in range(n_heat):
            kernels.thermal(self.tissue,muscle_pos,material_dt/n_heat,self.power)
            if self.hot_control is not None:
                kernels.thermal(self.hot_control,muscle_pos,material_dt/n_heat,self.power)
        self.material_time+=material_dt
        support=kernels.apply_loads(self,H)
        kernels.handles(self,H,frac,support)
        self.integrate(H,final)

    def integrate(self,H,final):
        f=self.forces; tau=self.moments
        self.applied[0][:]=f
        self.applied[1][:]=tau
        self.applied[2][:]=self.pos
        if not self.b._backend.apply_forces_and_torques_at_position(*self.force_desc,True):
            raise RuntimeError('native force submission failed')
        self.sim.simulate(H,self.time); self.sim.fetch_results(); self.time+=H
        # PhysX net contact impulse from the measured linear momentum balance.
        # All custom interactions are subtracted. This avoids asking PhysX for
        # per-triangle material IDs on primitive and convex collision shapes.
        if self.stage.startswith(('fork','released')):
            impulse=kernels.fetched(self,H,self.b.get_transforms(),self.b.get_velocities())
        else:
            self.read()
            impulse=kernels.impulse(self,H)
        if self.bearing_tick:
            kernels.reactions(self,H,final)
        if self.stage=='fork_drop':
            j=self.food[10]; k=self.idx['fork']
            self.drop_trace.append(dict(sim_s=self.time,bite_m=self.pos[j].tolist(),fork_m=self.pos[k].tolist(),
                bite_vz_m_s=float(self.vel[j,2]),bite_net_contact_N=float(impulse[j,2]/H),
                fork_load_N=float(-impulse[k,2]/H),tine_gap_m=float(self.pos[j,2]-.247*HEIGHT[5]-self.pos[k,2]-.00075)))

    def advance(self):
        self.torques={}; self.force_log={}; self.blade_power=0.; self.grip_load=0.
        self.contact_rows=None
        self.last_patches={}
        self.fluid_loads=self.dressing_loads()
        self.knob=self.eng.get_rigidbody_transformation('/World/Jet1')['rotation']
        self.knob=float(abs(2*np.arctan2(self.knob[2],self.knob[3])))
        self.power=min(1.,self.knob/np.deg2rad(96))*2250*.82
        prev=self.tissue.cover.copy(); old_film=self.tissue.film.copy()
        self.contact_impulse.fill(0)
        filming=self.window and self.window[1]<=self.tick+1<=self.window[2]
        # Use the corresponding pool89 route schedule, independent of which
        # shots are requested. All material substeps sum to the actual 50 ms.
        free=(self.stage.startswith(('dose_','pour_','lower_whisk','whisk','greens_',
              'leaves_first','last_bed','last_bite','serve_','plate_slice','exposed_face','spoon_fill',
              'drizzle','return_scoop','dry_control','leaf_pickup','bed_complete')))
        # Keep the two original fine bed_complete samples, irrespective of
        # the new (longer) sensor window. Full mode uses 12 throughout travel.
        bed_probe=self.stage=='bed_complete' and self.tick-self.stage_start<2
        self.step_count=5 if self.repair and free and not bed_probe and self.tick>=self.fine_until and not self.stage.startswith(('plate_slice','last_bed','leaves_first')) else 12
        # Retain fine contact integration once the full plate is loaded, even
        # during spoon travel. Halve the step again for the narrow tine bed.
        if self.stage.startswith(('spoon_fill','drizzle','return_scoop','dry_control')):
            self.step_count=12
        if self.stage.startswith(('fork','released')):self.step_count=24
        self.bite_pairs.fill(0)
        self.bearing.fill(0)
        self.bearing_tick=bool(filming or self.stage.startswith(('bed_complete','fork','released','plate_slice','drizzle','return_scoop','dry_control','drain')))
        kernels.inputs(self)
        kernels.bind_loads(self)
        kernels.bind_feedback(self)
        dt=DT/self.step_count
        if (self.stage.startswith(('fork','released')) and self.cut_id is None
                and self.cut.min()>=1 and self.thermal_rate==1 and self.hot_control is None
                and len(self.held)<=1):
            # Fixed controller inputs, fresh feedback and thermal transfer
            # at all 24 steps. No decimation of contacts, motion or forces.
            command=kernels.Service(self,dt)
            for j in range(self.step_count):
                self.opening+=max(-.085*dt,min(self.jaw_target-self.opening,.085*dt))
                command.apply(self,(j+1)/self.step_count)
                self.integrate(dt,j+1==self.step_count)
            command.observe(self)
        else:
            for j in range(self.step_count):
                self.substep(dt,(j+1)/self.step_count,final=j+1==self.step_count)
        kernels.observe(self)
        kernels.observe_loads(self)
        self.goal_prev={n:v.copy() for n,v in self.goal.items()}
        self.splash=float(np.sum(np.abs(self.tissue.cover-prev)*self.tissue.mass)/100 +
                    np.abs(self.tissue.film-old_film).sum()*.12)
        kh,kc=.65*self.tissue.cover.mean(axis=1)
        total=kh+kc+.013
        equilibrium=(kh*self.tissue.hot+kc*self.tissue.cold+.013*21)/total
        self.basket_temp+=(equilibrium-self.basket_temp)*(-np.expm1(-total*DT*self.thermal_rate))
        self.last_support=np.abs(self.contact_impulse[self.food,2])/DT
        # Transmitted compression includes the supported load above each
        # lamina. Net force on a stationary leaf alone cancels this load.
        self.leaf_load=self.last_support[12:].copy()
        greens=self.pos[self.food[12:]]
        if np.any(greens[:,0]>0.):
            delta=self.pos[self.food[:12],None,:]-greens
            cover=np.clip(1.46-np.linalg.norm(delta[:,:,:2],axis=2)/.021,0.,1.)
            self.leaf_load+=self.last_support[:12]@(cover*(delta[:,:,2]>0)*(delta[:,:,2]<.045))
        def angle(n):
            return float(2*np.arctan2(float(self.tf[self.idx[n],4]),float(self.tf[self.idx[n],6])))
        self.dress.tilts={n:angle(n) for n in self.angles}
        self.dress.velocities={n:self.vel[self.idx[n],:3] for n in self.angles}
        self.dress.angular={n:float(self.vel[self.idx[n],4]) for n in self.angles}
        if self.dress.drops or self.dress.spoon.sum()>0 or self.dress.deposits:
            self.dress.rotation=rotations(self.tf[self.food,3:])
        self.dress.step(DT,[self.where(n) for n in CUPS],[angle(n) for n in CUPS],
                        self.where('whisk'),self.vel[self.idx['whisk'],:3],self.where('spoon'),angle('spoon'),
                        self.pos[self.food],self.rad,self.heights,NAMES+LEAVES)
        self.scrape=float(self.dress.shear_J)
        self.tick+=1
        if not self.docked:
            b=self.where('basket')
            local=self.pos[self.food[:12]]-b
            self.route.append(dict(tick=self.tick,stage=self.stage,basket_m=b.tolist(),
                payload_kg=self.basket_payload,radial_m=np.linalg.norm(local[:,:2],axis=1).tolist(),
                height_m=local[:,2].tolist(),goal_m=self.goal['basket'].tolist(),
                basket_contact_N=(self.contact_impulse[self.idx['basket']]/DT).tolist()))

    def observation(self):
        return dict(tick=self.tick,sim_s=self.tick*DT,stage=self.stage,body_order=self.names,
            material_time_s=self.material_time,thermal_rate=self.thermal_rate,substeps=self.step_count,
            leaf_compression=(1-1/(1+8*self.leaf_load)).tolist(),
            flow_g_s=float(self.dress.flow),impact_g_m_s2=float(self.dress.impact),
            tilt_rad=self.dress.tilts,emissions=self.dress.emissions,
            flying_m=[v[0].tolist() for v in self.dress.drops],
            droplet_g=[v[2].tolist() for v in self.dress.drops],
            quat_xyzw=self.tf[:,3:].tolist(),angular_rad_s=self.vel[:,3:].tolist(),
            torque_peak_Nm_work_J_duration_s_limit_Nm=self.torques,
            contact_points=self.contacts() if (self.window and self.window[1]<=self.tick<=self.window[2]) or
                  self.stage.startswith(('fork','released','plate_slice','drizzle','dock','quenched','return_scoop','dry_control','drain')) else [],
            docked=self.docked,basket_payload_kg=self.basket_payload,plate_tare_kg=DISH_KG,
            contact_plate_mean_N=self.bearing.tolist() if self.bearing_tick else None,
            bite_pair_vertical_N={n:float(v) for n,v in zip(self.receivers,self.bite_pairs) if v>0},
            plate_pose=self.tf[self.idx['plate']].tolist(),
            xyz_m=self.pos.tolist(),v_m_s=self.vel[:,:3].tolist(),cut=self.cut.tolist(),
            half_gap_m=self.opening,jaw_load_N=self.grip_load,contact_impulse_Ns=self.contact_impulse.tolist(),
            first_hot_s=self.first_wet.tolist(),last_hot_s=self.last_wet.tolist(),
            first_cold_s=self.first_chill.tolist(),peak_C=self.tissue.peak.tolist(),
            fracture_J=self.work.tolist(),hot_C=self.tissue.hot,cold_C=self.tissue.cold,
            jet_radians=self.knob,transmitted_W=self.power,hot_g=self.tissue.hot_g,cold_g=self.tissue.cold_g,
            basket_C=self.basket_temp,blade_W=float(self.blade_power),splash=float(self.splash),evap_rate_g_s=self.tissue.evap_rate,
            evaporation_g=self.tissue.vapour,drained_g=self.tissue.drained,
            tissue_C=self.tissue.T.tolist(),coagulated=self.tissue.set.tolist(),
            exudate_g=self.tissue.denatured_loss.tolist(),wet_film_g=self.tissue.film.tolist(),
            immersion_s=self.tissue.immersion.tolist(),quench_s=self.tissue.quench.tolist(),
            submerged=self.tissue.cover.tolist(),net_vertical_contact_N=self.last_support.tolist(),
            supports_order=NAMES+LEAVES,grasp=list(self.held),loads=self.force_log,
            bowl_g=self.dress.bowl.tolist(),cup_g=self.dress.stock.tolist(),spoon_g=self.dress.spoon.tolist(),
            dish_pool_g=self.dress.puddle.tolist(),pool_reaction_N=.00981*float(self.dress.puddle.sum()),
            spills_g=self.dress.spill.tolist(),deposited_g={k:v.tolist() for k,v in self.dress.on.items()},
            mixing_work_J=float(self.dress.shear_J),mixed=float(self.dress.mix))
