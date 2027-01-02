"""Same-step plate coupling. No worker owns a live PhysX or USD object."""
from time import monotonic_ns as now
import numpy as np
from scipy.spatial.transform import Rotation
import linecontact, parcels, cooking, prep, flow, batch
from recipe import PAN,PLATES
from material import bounded


def displacement(rate, accel, damping, h):
    # Four semi-implicit drifts of the free tool. Its mass, isotropic
    # inertia, gravity and damping are those of the dynamic body in stage.py.
    d=1.-damping*h
    return h*((d+d*d+d**3+d**4)*rate + h*(4*d+3*d*d+2*d**3+d**4)*accel)


class Interval:
    """One 1/80 s exchange. GPU inputs are sealed before simulate_scene."""
    def __init__(self,k,dt):
        self.exchange_begin=now()
        self.r=k.rods
        self.dt=dt
        self.i=k.ti['Fork']
        self.owner=k.rods.concurrent
        assert dt==.0125 and self.owner.pan_job is None and self.owner.future is None and self.owner.air is None
        self.metrics={}
        self.active=False
        self.forking=k.forking
        self.offpan=(np.max(self.r.x[...,0])<PLATES[0,0]+.135 and
                     k.tools.xyz[k.ti['Sticks'],0]>PLATES[0,0]+.135+.009001)
        self.air=None
        self.overlap=False
        self.traction_ready=False
        self.projected=False
        if k.forking:
            center,self.rotation=k.fork_pose()
            self.center=center.astype(float)  # BodyTable overwrites xyz on fetch.
            if k.winding:self.r.grab((center,self.rotation))
            a=k.tools
            # Penetration impulses have already been added to rod velocities.
            # Apply the reciprocal wrench in all four rigid microsteps.
            if k.winding:
                a.force[self.i]+=self.r.normal_reaction
                a.torque[self.i]+=self.r.normal_moment
            self.active=self.r.hold is not None and len(self.r.hold)>0
            if self.active:
                self.arms=np.ascontiguousarray(self.rotation.apply(self.r.hold_offset))
                self.start=self.center+self.arms
                v=a.vel[self.i].astype(float)
                w=a.spin[self.i].astype(float)
                m=a.mass[self.i]
                dx=displacement(v,a.force[self.i]/m-[0,0,9.81],.25,dt/4)
                dw=displacement(w,a.torque[self.i]/(.002*m),1.,dt/4)
                # Predict the sweep of existing contacts ONLY. No prospective
                # catches. No target pose, held load or observation from t-dt.
                self.sweep=dx+Rotation.from_rotvec(dw).apply(self.arms)-self.arms

    def exchange(self,k):
        # All nodes left of -0.28 m. No parcel lies within the in-pan
        # radius there. Thermal interval(1) advances the solids only.
        # Use the start-state tensor before read(), then post the separate
        # evaporation debit once. No new solver step or modified pressure.
        assert self.offpan and self.air is not None
        flow.land(k,self.dt)
        cooking.interval(k,1,self.dt)
        self.r.transfer_heat(k.pan,self.air)
        self.air=None

    def submit(self,patch):
        r=self.r
        assert bool(len(patch))==self.active and r.pieces==4
        self.patch=patch
        if self.active:
            pts=r.x.reshape(-1,3)
            self.edge0=pts[r.hold]+r.hold_frac[:,None]*(pts[r.hold+1]-pts[r.hold])
            patch[:,3:6]+=self.sweep
        mass=r.mass*(1+r.u)+sum(r.film.values())*.001
        self.owner.future=linecontact.request(r,self.dt,mass,patch,4,9)
        self.sent=now()
        # Only this backend has two distinct fences. No off-pan job changes
        # the rod fields or held indices once submitted.
        self.overlap=self.offpan and linecontact.backend is linecontact.shared

    def join(self):
        job=self.owner.future
        r=self.r
        self.joined=now()
        self.owner.future=None
        if not linecontact.collect(job,r,self.patch):
            # Device failure does not commit any partial result. The initial
            # fields have had no writers since submit(), even on CPU fallback.
            linecontact.solve(r,self.dt,self.patch,4,9)
        self.metrics.update(submitted_ns=self.sent,join_begin_ns=self.joined,
                            joined_ns=now(),reaction_step=4 if self.active else None)
        r.overlap_ns=self.joined-self.sent if job[0] is not None else 0

    def traction(self):
        # This fence only needs the sealed 80 Hz rod packet and the
        # starting arms. It neither samples nor modifies the live rigid view.
        if linecontact.backend is linecontact.shared:
            begin=now()
            status=linecontact.direct.rod_traction(self.patch.ctypes.data,len(self.patch))
            self.metrics.update(traction_begin_ns=begin,traction_end_ns=now())
            if status:raise RuntimeError(('rod traction fence',status))
            self.early=self.patch[:,6:9].copy()
        else:
            self.join()
        pair=np.empty((2,3))
        if not self.arms.flags.c_contiguous or self.arms.dtype!=np.float64:
            raise ValueError('invalid arm layout')
        if batch.wrench(len(self.patch),*batch.ptr(self.patch,self.arms,pair)):
            raise ArithmeticError("fork exceeded wet traction envelope")
        self.force,self.moment=pair
        self.traction_ready=True

    def kick(self,table,k,row):
        # Preserve the true pre-kick twist after the third fetch, and
        # the same anchors and fourth-only adhesive impulse.
        self.pre_xyz,self.pre_twist=table.fork_sample(row)
        self.metrics['sample_ns']=now()
        if not self.traction_ready:self.traction()
        a=k.tools
        before=table.forces[row].astype(float)
        table.forces[row]=a.force[self.i]+4*self.force
        table.torques[row]=a.torque[self.i]+4*self.moment
        # The actor ledger records the actual interval average. Pack()
        # has already accounted for the regular loads at all four steps.
        a.force[self.i]+=self.force
        a.torque[self.i]+=self.moment
        residual=(table.forces[row]-before)*(.25*self.dt)-self.force*self.dt
        self.metrics.update(impulse_Ns=(self.force*self.dt).tolist(),
            moment_Nms=(self.moment*self.dt).tolist(),roundoff_Ns=float(np.linalg.norm(residual)),
            kick_force_N=table.forces[row].tolist(),kick_torque_Nm=table.torques[row].tolist())

    def projection(self):
        # After the last force submission, only the rod stream owns these
        # outputs. Fetch pressure, verify the early wrench and evaluate
        # the bend while PhysX integrates the fourth microstep.
        if self.owner.future is not None:self.join()
        if 'traction_begin_ns' in self.metrics:
            if not np.array_equal(self.early,self.patch[:,6:9]):
                raise RuntimeError('reaction differs from final projection')
            self.r.contact_join_ns+=self.metrics['traction_end_ns']-self.metrics['traction_begin_ns']
        r=self.r
        if self.active:
            self.kick_moment=self.moment+np.cross(self.center-self.pre_xyz,self.force)
        # Bend uses only the final rod geometry. No rigid view access.
        self.bend=r.projection_bend()
        self.projected=True

    def finish(self,k):
        if not self.projected:self.projection()
        pose=k.fork_pose() if self.forking else None
        r=self.r
        feedback=None
        if self.active:
            # Actual final metal and actual final rod determine slip, the
            # registered anchors and work. Never publish a predicted pose.
            p=self.patch
            end=np.ascontiguousarray(pose[0]+pose[1].apply(r.hold_offset))
            fields=p,self.start,end,self.edge0,r.x,r.v
            if not all(a.flags.c_contiguous and a.dtype==np.float64 for a in fields):
                raise ValueError('invalid wet fork data layout')
            stats=np.empty(8)
            if batch.feedback(len(p),*batch.ptr(*fields),self.dt,stats.ctypes.data):
                raise ValueError('invalid material edge in fork response')
            error,sweep,bound,work,rod,gap,load,energy=stats.tolist()
            feedback=(self.force,self.moment,load,energy)
            # Compare constraint work over the sweep with actual kick
            # work at the midpoint twist of the loaded rigid microstep.
            a=k.tools
            velocity=.5*(self.pre_twist[:3]+a.vel[self.i])
            spin=.5*(self.pre_twist[3:]+a.spin[self.i])
            torque=self.kick_moment
            kick_work=float(self.dt*(velocity@self.force+spin@torque))
            self.metrics.update(kick_work_J=kick_work,max_sweep_error_m=error,
                sweep_work_error_J=sweep,sweep_work_bound_J=bound,
                tool_work_J=work,rod_work_J=rod,max_gap_m=gap,patches=len(p))
            k.tools.work+=kick_work
        r.finish_projection(self.patch,pose,self.dt,feedback,self.bend)
        if self.forking and k.winding:r.fork_torque+=r.normal_moment


def advance(k,dt,start,plate_ns):
    """All connected partitions leave t together and join before t+dt."""
    r=k.rods
    a=k.tools
    f=k.food
    step=Interval(k,dt)
    r.parcels=None
    if not step.offpan:
        flow.land(k,dt)
        cooking.interval(k,1,dt)
        # The second portion may still be in the skillet. Use this
        # instant's in-pan mask, solids and rods for both impulses.
        r.parcels=parcels.contacts(r,f.xyz,k.inpan,k.collision_radius,dt,loads=k.food_reaction)
    st=k.ti['Sticks']
    r.step(dt,dt,k.pan,None,k.bend,a.xyz[st],a.vel[st],
           k.fork_pose() if k.forking else None,k.service,partition=step)
    t1=now()
    fm=f.mass[:,None]
    if k.solids is not None:
        ids,goals=k.solids
        f.force[ids]+=bounded(fm[ids]*(990*(goals-f.xyz[ids])-54*f.vel[ids]+[0,0,9.81]),fm[ids]*120)
    # Includes any pending one-time pan reaction on crossing into service.
    # This path consumes the entire buffer before advancing its own clock.
    f.force=bounded(f.force+k.food_reaction,fm*225)
    k.food_reaction.fill(0.)
    rigid_start=now()
    parts=k.table.step(k,dt,4,partition=step)
    rigid_end=now()
    assert step.air is None
    step.finish(k)
    prep.release_bonds(k)
    cover=a.xyz[k.ti['Cover']]
    k.lid=np.linalg.norm(cover[:2]-PAN[:2])<.014 and .039<cover[2]-PAN[2]<.058
    k.snap_count+=r.snap
    k.process+=dt
    k.t+=dt
    k.substeps_ns.append(dict(loads=rigid_start-t1+step.exchange_begin-start,
        plate_contact=plate_ns,rigid=rigid_end-rigid_start,pan_barrier=0,
        exchange_contact=t1-step.exchange_begin,strands=now()-rigid_end,
        base_load_overlap=0,plate_overlap=r.overlap_ns,contact_wait=r.contact_wait_ns,
        contact_join=r.contact_join_ns,contact_stream=r.stream_ns,physx_steps=4,
        partition=step.metrics,rigid_parts=parts))
