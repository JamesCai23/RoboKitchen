import time
import numpy as np
import omni.physx
import omni.physics.tensors as tensors
from pxr import UsdUtils, UsdPhysics as P
from scipy.spatial.transform import Rotation
from .geometry import ORIGIN,PAN
from .scene import FOOD,TOFU,ONION,BEEF,ROOT,FIX,REST_AXIS,LIP_R,SEAT
from .cook import Cook
from .immersion import PIVOT

H=1/240
DT=.05

def clamp_rows(array,limit):
    mag=np.linalg.norm(array,axis=1)
    return array*np.minimum(1,np.asarray(limit)/np.maximum(1e-12,mag))[:,None]

class Dynamics:
    def __init__(self,sc,case='recipe',boundary=None):
        self.sc=sc;self.case=case;self.cook=Cook(sc,case)
        # The cutting edge consumes tissue under an explicit cohesive law. The heel still hits the board.
        pairs=P.FilteredPairsAPI.Apply(sc.body_prim['knife']).CreateFilteredPairsRel()
        for n in TOFU+ONION:pairs.AddTarget(sc.body_prim[n].GetPath())
        self.sid=UsdUtils.StageCache.Get().Insert(sc.s).ToLongInt()
        self.sim=omni.physx.get_physx_simulation_interface()
        self.engine=omni.physx.get_physx_interface()
        self.sim.attach_stage(self.sid)
        print('NATIVE_ATTACHED',case,self.sid,time.monotonic(),flush=True)
        # A restored stack already has active contacts. Prime with one solver
        # substep, so overlap correction acts over 1/240 s instead of 1 us.
        self.prime_dt=H if boundary is not None else 1.e-6
        self.sim.simulate(self.prime_dt,0.)
        print('NATIVE_PRIME_SUBMITTED',case,time.monotonic(),flush=True)
        self.sim.fetch_results()
        print('NATIVE_PRIME_FETCHED',case,time.monotonic(),flush=True)
        self.view=tensors.create_simulation_view('numpy',self.sid)
        self.global_body=self.view.create_rigid_body_view('/World/*')
        gpose=self.global_body.get_transforms().copy()
        gvel=self.global_body.get_velocities().copy()
        gm=self.global_body.get_masses().copy()
        if not len(gm) or not np.isfinite(gpose).all():raise RuntimeError('Incomplete global PhysX body tensor')
        self.global_body.apply_forces_and_torques_at_position(np.zeros((len(gm),3),'f'),None,None,np.arange(len(gm),dtype='uint32'),True)
        self.body=self.view.create_rigid_body_view(ROOT+'*')
        self.hinge=self.view.create_rigid_body_view(FIX+'/Pan')
        assert self.hinge.count==1
        self.lift=0.;self.drive_Nm=0.;self.lift_J=0.;self.pan_load=0.;self.spoon_load=0.
        self.names=[p.split('Dish_',1)[1] for p in self.body.prim_paths]
        if set(self.names)!=set(sc.mass):raise RuntimeError(('actor inventory',self.names,list(sc.mass)))
        self.index={n:i for i,n in enumerate(self.names)}
        self.m=self.body.get_masses().reshape(-1).astype(float)
        self.inertia=self.body.get_inertias()[:,0].copy()
        self.paths=self.body.prim_paths
        # Fetch and drive the pan and all task bodies in one native view.
        # Resolve the rows by prim path even if the backend reorders them.
        required=[*self.paths,FIX+'/Pan']
        self.batch=self.view.create_rigid_body_view(required)
        paths=list(self.batch.prim_paths)
        if sorted(paths)!=sorted(required):raise RuntimeError(('Batch body paths',paths))
        rows=np.array([paths.index(p) for p in required],dtype=np.intp)
        self.pan_row=int(rows[-1])
        self.rows=slice(None,-1) if np.array_equal(rows,np.arange(len(paths))) else rows[:-1]
        self.ids=np.arange(len(paths),dtype='uint32')
        self.force_buffer=np.zeros((len(paths),3),'f')
        self.torque_buffer=np.zeros_like(self.force_buffer)
        initial=self.batch.get_transforms()[rows]
        if not (np.array_equal(initial[:-1],self.body.get_transforms()) and
                np.array_equal(initial[-1],self.hinge.get_transforms()[0])):
            raise RuntimeError('Batch does not match separate native reads')
        print('NATIVE_BATCH',paths,flush=True)
        self.contactview=self.view.create_rigid_contact_view(ROOT+'*')
        self.contactidx=np.array([self.index[p.split('Dish_',1)[1].split('/')[0]] for p in self.contactview.sensor_paths],int)
        self.contact=np.zeros((len(self.names),3)); self.read()
        self.tools=[n for n in self.names if n not in FOOD]
        self.targets={n:sc.home[n].copy() for n in self.tools}
        self.axes={n:np.eye(3) for n in self.names}
        self.axes['skimmer']=REST_AXIS.copy()
        self.limits=np.array([max(.65,sc.mass[n]*98) for n in self.names])
        self.links=np.array([(self.index[a],self.index[b],axis) for a,b,axis in sc.links])
        self.a,self.b,self.axis=self.links.T
        self.rest=np.array([sc.start[b]-sc.start[a] for a,b,_ in sc.links])
        self.food_ids=np.array([self.index[n] for n in FOOD])
        self.seam_top=np.array([max(sc.half[x][2],sc.half[y][2]) for x,y,_ in sc.links])
        self.reduced_mass=self.m[self.a]*self.m[self.b]/(self.m[self.a]+self.m[self.b])
        self.resistance=np.where(self.a==self.b,0,np.where(np.arange(len(self.a))<10,.16,.24))
        self.broken=np.zeros(len(sc.links),bool);self.cutwork=np.zeros(len(sc.links));self.pen=np.zeros(len(sc.links))
        self.cutting=False;self.knife_work=0.;self.lastforce=np.zeros_like(self.contact);self.tick=0;self.t=0.
        self.scooping=False;self.simmer=False;self.compress=1.;self.grip=None
        self.energy=np.zeros(len(self.names));self.events=[];self.label='reset'
        if boundary is not None:
            raise ValueError("The robot starts from reset.")
        self.cook.advance(self,self.prime_dt,1.)
        print('NATIVE_BODIES',len(gpose),len(self.names),'contact sensors',self.contactview.sensor_count,flush=True)

    def read(self):
        p=self.batch.get_transforms()
        v=self.batch.get_velocities()
        xyz=p[:,:3].astype(float)-ORIGIN
        rot=Rotation.from_quat(p[:,3:]).as_matrix()
        self.pos=xyz[self.rows]
        self.rot=rot[self.rows]
        self.vel=v[self.rows].copy()
        basin=self.cook.pan
        basin.center=xyz[self.pan_row]
        basin.rot=rot[self.pan_row]
        self.pitch=np.arctan2(basin.rot[0,2],basin.rot[2,2])
        self.omega=float(v[self.pan_row,4])

    def tip_pan(self,h=H):
        basin=self.cook.pan
        self.drive_Nm=0.
        # The shaft torque counters the weight of skillet and pooled liquid.
        # Removing drive returns the empty pan to the lower stop under gravity.
        local_x=basin.water_x
        if self.lift:
            balance=(.46*9.81*PIVOT+self.pan_load*(PIVOT-local_x))*np.cos(self.pitch)
            self.drive_Nm=float(np.clip(balance+4.4*(self.lift-self.pitch)-.46*self.omega,-2.,2.))
        self.lift_J+=self.drive_Nm*self.omega*h
        tau=self.drive_Nm+self.pan_load*local_x*np.cos(self.pitch)
        self.force_buffer[self.pan_row,2]=-self.pan_load
        self.torque_buffer[self.pan_row,1]=tau

    def intervals(self):
        # Split a 240 Hz interval into five when a released lid is closing
        # an actual gap, rocking or losing support. Re-evaluate on fetched
        # poses, independent of camera, clock, recipe and evidence windows.
        lid=self.index['lid']
        pan=self.cook.pan
        self.refined_mask=0
        self.actual_substeps=0
        for i in range(12):
            n=1
            if 'lid' not in self.targets and np.linalg.norm(self.pos[lid,:2]-pan.center[:2])<.02:
                axis=pan.rot[:,2]
                clearance=axis@(self.pos[lid]-pan.center)-SEAT
                slope=np.linalg.norm(axis@self.rot[lid,:,:2])
                if (abs(clearance-LIP_R*slope)>.000010 or abs(self.vel[lid,2])>.009
                        or abs(self.omega)>.020 or LIP_R*slope>.000115):
                    n=5
                    self.refined_mask|=1<<i
            self.actual_substeps+=n
            for _ in range(n):
                yield H/n,12*n

    def advance(self):
        active=np.array([self.index[n] for n in self.targets],int)
        tgt=np.array(list(self.targets.values())).reshape(-1,3)
        ori=np.array([self.axes[n] for n in self.targets]).reshape(-1,3,3)
        f_contact=np.zeros_like(self.contact)
        self.knife_work=0.
        self.pan_load=.00981*(self.cook.pan.lots@self.cook.densities+self.cook.pan.foam)
        self.spoon_load=.00981*(self.cook.scoop@self.cook.densities+self.cook.foam_carried)
        # Start with the already fetched final sample from the previous tick.
        # No pose or velocity changes take place between feedback iterations.
        self.solve_s=0.
        ma_active=self.m[active,None]
        limits=self.limits[active]
        inertia=self.inertia[active,None]
        for h,weight_denominator in self.intervals():
            self.tip_pan(h)
            f=np.zeros_like(self.contact);tau=np.zeros_like(f)
            if len(active):
                acceleration=1000*(tgt-self.pos[active])-59*self.vel[active,:3]
                acceleration[:,2]+=9.81
                f[active]=clamp_rows(acceleration*ma_active,limits)
                er=Rotation.from_matrix(ori@self.rot[active].transpose(0,2,1),assume_valid=True).as_rotvec()
                tau[active]=clamp_rows(inertia*(680*er-44*self.vel[active,3:]),.18)
            # Held liquid and scum load the native actuator. Feed forward the
            # weight within its original force cap, leaving acceleration drag.
            sk=self.index['skimmer']
            if self.spoon_load:
                load_mass=self.spoon_load/9.81
                if 'skimmer' in self.targets:
                    f[sk]=clamp_rows((f[sk]*(1+load_mass/self.m[sk]))[None],self.limits[sk])[0]
                f[sk]=(f[sk]-[0,0,self.spoon_load])/(1+load_mass/self.m[sk])
            # After final separation all seam forces and cutting work are zero.
            if not self.broken.all():
                # Elastic bonds carry shear/tension until the native edge sweeps each full seam.
                a,b=self.a,self.b
                d=self.pos[b]-self.pos[a]-self.rest
                ma=self.reduced_mass
                traction=clamp_rows((900*d+37*(self.vel[b,:3]-self.vel[a,:3]))*ma[:,None],1.7)
                traction[self.broken]=0.
                np.add.at(f,a,traction);np.add.at(f,b,-traction)
                blade=self.index['knife'];edge=self.pos[blade];axis=self.rot[blade,:,0]
                mid=(self.pos[a]+self.pos[b])/2
                delta=mid-edge
                across=np.abs(-axis[1]*delta[:,0]+axis[0]*delta[:,1])
                along=delta[:,:2]@axis[:2]
                top=self.seam_top
                depth=np.clip(mid[:,2]+top-edge[2],0,2*top)
                # The active edge can advance a seam only on the board, within
                # the actual food thickness, with measurable downward motion.
                hit=(self.cutting & (across<.00325) & (np.abs(along)<.069) &
                     (np.abs(axis[self.axis])<.14) & (edge[2]>.014) &
                     (edge[2]<=mid[:,2]+top) & (mid[:,2]<.065) & ~self.broken)
                advance=np.where(hit & (self.vel[blade,2]<0),np.maximum(0.,depth-self.pen),0.)
                self.pen+=advance
                resistance=self.resistance
                self.cutwork+=resistance*advance
                pressing=hit&(depth>0)&(self.vel[blade,2]<.001)
                r=resistance*pressing
                f[blade,2]+=r.sum();np.add.at(f[:,2],a,-r/2);np.add.at(f[:,2],b,-r/2)
                self.knife_work+=np.dot(resistance,advance)
                new=(self.pen>=np.maximum(.0005,2*top-.0035))&~self.broken
                for j in np.flatnonzero(new):
                    self.events.append(dict(tick=self.tick,pair=self.sc.links[j][:2],penetration_m=self.pen[j],fracture_J=self.cutwork[j]))
                self.broken|=new
            # Displaced liquid reacts on immersed food. Native gravity/contact alone supports the released solids.
            for basin in (self.cook.pan,self.cook.bowl):
                if basin.depth<.0001:continue
                food=self.food_ids;p=self.pos[food]
                immersed=basin.immersion(p,self.cook.hh)
                f[food,2]+=9.81*self.m[food]*.87*immersed
                f[food]-=immersed[:,None]*self.m[food,None]*4.2*self.vel[food,:3]
            if self.grip:
                # Compliant carrying pads, engaged only once the two measured tip positions bracket the piece.
                n=self.grip; k=self.index[n]
                tips=[self.index['stick0'],self.index['stick1']]
                center=self.pos[tips].mean(axis=0)
                err=center-self.pos[k]
                if np.linalg.norm(err)<.042 and abs(self.pos[tips[0],1]-self.pos[tips[1],1])<.09:
                    force=self.m[k]*(1600*err+65*(self.vel[tips,:3].mean(axis=0)-self.vel[k,:3])+[0,0,9.81])
                    force=clamp_rows(force[None],2.8)[0]
                    f[k]+=force
                    # The external stick mounts bear the equal and opposite grip reaction.
                    f[tips]-=force/2
            if not np.isfinite(f).all() or not np.isfinite(tau).all():
                raise FloatingPointError('nonfinite feedback')
            self.lastforce=f.copy()
            self.energy+=np.einsum('ij,ij->i',f,self.vel[:,:3])*h
            self.force_buffer[self.rows]=f
            self.torque_buffer[self.rows]=tau
            self.batch.apply_forces_and_torques_at_position(
                self.force_buffer,self.torque_buffer,None,self.ids,True)
            start=time.monotonic()
            self.sim.simulate(h,self.t);self.sim.fetch_results();self.t+=h
            self.solve_s+=time.monotonic()-start
            # Sum impulses / DT. Each refined force has one fifth the weight.
            np.add.at(f_contact,self.contactidx,self.contactview.get_net_contact_forces(h)/weight_denominator)
            self.read()
        self.contact=f_contact
        if not np.isfinite(self.pos).all():raise FloatingPointError('Nonfinite native pose')
        self.cook.advance(self,DT,self.compress);self.tick+=1

    def state(self):
        return dict(tick=self.tick,substeps=getattr(self,"actual_substeps",12),refined_mask=getattr(self,"refined_mask",0),
            phase=self.label,sim_s=self.t,case=self.case,
            xyz_m=self.pos,velocity=self.vel,force_N=self.lastforce,net_contact_N=self.contact,external_work_J=self.energy,
            hinge=dict(center_m=self.cook.pan.center,rotation=self.cook.pan.rot,angle_rad=self.pitch,
                       commanded_rad=self.lift,speed_rad_s=self.omega,torque_Nm=self.drive_Nm,limit_Nm=2.,
                       work_J=self.lift_J,liquid_N=self.pan_load,liquid_center_x_m=self.cook.pan.water_x),
            scoop_load_N=self.spoon_load,rotation=self.rot,targets=self.targets,grip=self.grip,broken_bonds=self.broken,cut_work_J=self.cutwork,cook=self.cook.state())
    def close(self):
        self.sim.detach_stage()
