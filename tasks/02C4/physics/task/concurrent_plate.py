"""Schedule the off-pan heat update and the exact, current-pose plate solve."""
import copy
from time import monotonic_ns as now
import numpy as np
from recipe import PLATES
import linecontact,pickup,batch
from ctypes import c_void_p,c_double,c_int
_same=linecontact.lib.same_plate
_same.argtypes=[c_void_p]*4+[c_double]+[c_void_p]*6+[c_int]
_same.restype=c_int

def unchanged(r,patch):
    arrays=r.x,r.v,r.u,*r.film.values(),patch
    if (len(arrays)!=9 or r.x.shape!=r.v.shape or r.x.shape!=r.u.shape+(3,)
            or r.u.size!=4680 or any(a.shape!=r.u.shape for a in arrays[3:-1])
            or patch.shape!=(len(patch),10) or len(patch)>14
            or any(a.dtype!=np.float64 or not a.flags.c_contiguous for a in arrays)):
        return False
    return bool(_same(linecontact.packet.ctypes.data,*(v.ctypes.data for v in arrays[:3]),
                      r.mass,*(v.ctypes.data for v in arrays[3:]),len(patch)))

class PlateJob:
    def __init__(self):
        self.future=self.air=self.pan_job=None
        self.early_grab=False
    def begin(self,k,dt):
        # Runs inside the first CPU PhysX simulation, after *all* bed loads.
        r=k.rods
        assert self.future is None and self.air is None
        self.early_grab=False
        r.overlap_ns=0
        if (dt!=.0125 or k.service is not None or k.transport is not None
            or r.in_cradle or r.free_time<.4 or k.rate!=1 or r.link.any()
            or not np.max(r.x[...,0])<PLATES[0,0]+.135
            or not np.min(r.x[...,0])<-.30):
            return
        # Entire bundle at x < -0.28. Even the steam region starts at
        # x=0.106. No water request, bath/metal flux or film transfer.
        # Fork sampling uses pre-diffusion u, so keep u private until step.
        a=copy.copy(r)
        a.u=r.u.copy()
        fields=(a.u,a.skin,a.core,a.wet,a.heat_work[2],*a.film.values())
        if (len(fields)==10 and all(v.flags.c_contiguous and v.size==4680
                and v.dtype==(bool if i==3 else np.float64) for i,v in enumerate(fields))):
            state=np.zeros(6)
            state[0]=batch.air_cooling(dt,a.mass,*batch.ptr(*fields))
        else:
            state=a.therm(k.pan,dt,air_only=True)
        self.air=(a,state)
        if not (k.forking or k.winding):self.launch(r,None,dt)
    def fetched(self,k,dt):
        if self.air is None or self.future is not None:return
        # Do not extrapolate the fork. Both pickup and slip need the
        # actual pose after the final result fetch of this material step.
        pose=k.fork_pose()
        if k.winding:
            k.rods.grab(pose)
            self.early_grab=True
        self.launch(k.rods,pose if k.forking else None,dt)
    def launch(self,r,pose,dt):
        a,_=self.air
        self.patch=pickup.patches(r,pose)
        # Pack once, directly on the control thread. No worker scheduling,
        # secondary solver copy or GIL handoff between simulate and flush.
        mass=a.mass*(1+a.u)+sum(a.film.values())*.001
        self.future=linecontact.request(a,dt,mass,self.patch,4,9)
        # Direct submit snapshots inputs in pinned memory before asynchronous transfer.
        # The input stays immutable until rod_wait. The isolated child
        # owns its mapping, so that backend still requires detached inputs.
        self.inputs=(r.x.copy(),r.v.copy(),a.u,mass,self.patch) if linecontact.backend is linecontact.isolated else None
    def apply_heat(self,r,p,dt):
        if self.air is None:return False
        assert dt==.0125
        a,state=self.air
        self.air=None
        r.u[:]=a.u
        r.transfer_heat(p,state)
        return True
    def join(self,r,patch,dt):
        if self.future is None:return False
        future,self.future=self.future,None
        # A solid chopstick hit or any other input change requires
        # draining this reply without publishing it, then solving live.
        match=dt==.0125 and r.pieces==4
        if self.inputs is None:
            match=match and unchanged(r,patch)
        else:
            live=(r.x,r.v,r.u,r.mass*(1+r.u)+sum(r.film.values())*.001,patch)
            match=match and all(v.shape==b.shape and np.array_equal(v.view('u8'),b.view('u8'))
                                for v,b in zip(live,self.inputs))
        t=now()
        ok=linecontact.collect(future,r,patch,match)
        r.overlap_ns=(t-future[3] if future[0] is not None else 0) if ok else -(now()-future[3])
        return ok
    def launch_pan(self,r,patch,dt):
        # Parcel reaction for the next rigid solve has already been accumulated.
        # No fork, no dish contact and no intervening controller in this interval.
        assert self.future is None and self.pan_job is None and not len(patch)
        mass=r.mass*(1+r.u)+sum(r.film.values())*.001
        passes=9 if r.pieces==4 else 6
        self.pan_job=(linecontact.request(r,dt,mass,patch,r.pieces,passes),patch,dt)
    def join_pan(self,r,timing):
        future,patch,dt=self.pan_job
        self.pan_job=None
        start=now()
        if not linecontact.collect(future,r,patch):
            # Original input packet is still live in the material arrays.
            linecontact.solve(r,dt,patch,future[1],future[2])
        # Never publish a step that could have needed the plate solver.
        if not np.min(r.x[...,0])>PLATES[0,0]+.135:
            raise RuntimeError('unexpected pan to dish crossing inside a material step')
        r.finish_projection(patch,None,dt)
        timing.update(contact_wait=now()-future[3],contact_stream=r.stream_ns,contact_join=r.contact_join_ns,
                      pan_overlap=start-future[3],pan_join=now()-start)
    def close(self):
        if self.pan_job is not None:
            job=self.pan_job[0]
            if job[0] is not None:linecontact.receive(job[0],job[1])
            self.pan_job=None
        # On a task exception, complete an outstanding read before
        # linecontact.close() retires the owner of the mapping.
        if self.future is not None and self.future[0] is not None:
            linecontact.receive(self.future[0],self.future[1])
        self.future=None
