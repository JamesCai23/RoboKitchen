"""One complete force/pose table, with renderer output only at exposure barriers."""
import numpy as np
from time import monotonic_ns as now,thread_time_ns as cpu
from time import sleep
from ctypes import c_int,c_void_p
from linecontact import lib
_pack=lib.pack_loads
_pack.argtypes=[c_int,c_int]+[c_void_p]*9
_pack.restype=c_int

def loaded_rows(force,torque):
    # Compare in the submitted tensor precision. Include pure moments,
    # subnormal loads and nonfinite values. No tolerance or sleeping rule.
    return np.flatnonzero(np.any((force!=0)|(torque!=0),axis=1))

class BodyTable:
    def __init__(self,k):
        self.view=k.solver.view.create_rigid_body_view(['/World/Foods/*','/World/Tools/*'])
        self.view.get_transforms()
        self.view.get_velocities()
        paths=list(self.view.prim_paths)
        self.parts=k.food,k.tools
        expected=[o['path'] for group in self.parts for o in group.r]
        if len(paths)!=len(expected) or set(paths)!=set(expected):raise ValueError('incomplete dynamic table')
        self.ids=np.arange(len(paths),dtype=np.uint32)
        self.forces,self.torques,self.points=np.empty((3,len(paths),3),np.float32)
        # Isaac 6 NumPy frontend would rebuild these four TensorDesc objects
        # at every microstep. This table never rebinds or resizes its buffers.
        self.apply=self.view.apply_forces_and_torques_at_position
        self.args=(self.forces,self.torques,self.points,self.ids,True)
        frontend=getattr(self.view,'_frontend',None)
        backend=getattr(self.view,'_backend',None)
        if (getattr(frontend,'device',None)=='cpu' and hasattr(frontend,'get_tensor_desc')
                and hasattr(backend,'apply_forces_and_torques_at_position')):
            desc=tuple(frontend.get_tensor_desc(x) for x in self.args[:4])
            if all(getattr(a,'data_address',None)==x.ctypes.data for a,x in zip(desc,self.args)):
                self.args=(*desc,True)
                self.apply=backend.apply_forces_and_torques_at_position
                print('RIGID_DESCRIPTORS',len(paths),flush=True)
        self.active=self.ids.copy()
        self.subsets={}
        self.descriptor=frontend.get_tensor_desc if self.args[0] is not self.forces else None
        self.rows=[]
        for group in self.parts:
            index=np.array([paths.index(r['path']) for r in group.r])
            self.rows.append(slice(index[0],index[-1]+1) if np.all(np.diff(index)==1) else index)
        print('RIGID_BATCH',len(paths),'contiguous',[isinstance(s,slice) for s in self.rows],flush=True)
        self.setup_read()
        self.read()
        self.setup_pack()
    def setup_pack(self):
        self.work_power=np.empty(2)
        self.dest=tuple(v.ctypes.data for v in (self.forces,self.torques,self.points))
        self.active_addr=self.active.ctypes.data
        self.power_addr=self.work_power.ctypes.data
        self.dense=(len(self.ids)==317 and all(isinstance(v,slice) for v in self.rows)
                    and self.rows[0].start==0 and self.rows[0].stop==self.rows[1].start)
    def setup_read(self):
        # These arrays belong to the live controller only. A detached
        # observation, Fabric check and per-tick log each own their copies.
        self.targets=[]
        for a,target in zip(self.parts,self.rows):
            n=len(a.r)
            a.xyz=np.empty((n,3),np.float32)
            a.quat=np.empty((n,4),np.float32)
            vel=np.empty((n,6),np.float32)
            a.vel=vel[:,:3];a.spin=vel[:,3:]
            self.targets.append((a,target,vel))
    def read(self):
        transforms=self.view.get_transforms()
        velocity=self.view.get_velocities()
        if transforms.dtype!=np.float32 or velocity.dtype!=np.float32:
            raise RuntimeError('unexpected PhysX tensor precision')
        for a,target,vel in self.targets:
            tr=transforms[target]
            a.xyz[:]=tr[:,:3]
            a.quat[:]=tr[:,3:]
            a._rotation=None
            vel[:]=velocity[target]
    def pack(self,h):
        if self.dense:
            size=0
            for i,(a,target) in enumerate(zip(self.parts,self.rows)):
                f,t,v,p=a.force,a.torque,a.vel,a.xyz
                if not (f.dtype==t.dtype==np.float64 and v.dtype==p.dtype==np.float32
                        and f.flags.c_contiguous and t.flags.c_contiguous and p.flags.c_contiguous
                        and f.shape==t.shape==v.shape==p.shape==(target.stop-target.start,3)
                        and v.strides==(24,4) and a.spin.strides==v.strides
                        and a.spin.ctypes.data==v.ctypes.data+12):
                    break
                size+=_pack(len(f),target.start,f.ctypes.data,t.ctypes.data,v.ctypes.data,p.ctypes.data,
                            *self.dest,self.active_addr+4*size,self.power_addr+8*i)
                a.increment=float(self.work_power[i]*h)
            else:return size
        for a,target in zip(self.parts,self.rows):
            a.increment=float(np.sum(a.force*a.vel+a.torque*a.spin)*h)
            self.forces[target]=a.force
            self.torques[target]=a.torque
            self.points[target]=a.xyz
        rows=loaded_rows(self.forces,self.torques)
        self.active[:len(rows)]=rows
        return len(rows)
    def fork_sample(self,row):
        # No controller state is advanced or published. The third fetch
        # is complete, so read the actual twist just before the impulse.
        return (self.view.get_transforms()[row,:3].astype(float),
                self.view.get_velocities()[row].astype(float))
    def step(self,k,dt,n,partition=None):
        size=self.pack(dt/n)
        kick=partition is not None and partition.active
        if kick:
            assert n==4
            target=self.rows[1]
            fork=target.start+partition.i if isinstance(target,slice) else target[partition.i]
            # Even a perfectly balanced drive must accept the final reaction.
            if size and fork not in self.active[:size]:
                self.active[size]=fork
                size+=1
        # Same unrounded application anchor throughout this material interval.
        sim=k.solver.sim
        apply,params=self.apply,self.args
        # Tensor API takes full tables and a unique subset of absolute
        # view rows. Forces are re-applied at the original fixed anchors
        # on every microstep. Never skip a simulation or result fetch.
        if 0<size<len(self.ids):
            if size not in self.subsets:
                ids=self.active[:size]
                self.subsets[size]=(*params[:3],self.descriptor(ids) if self.descriptor else ids,True)
            params=self.subsets[size]
        simulate,fetch=sim.simulate_scene,sim.fetch_results_scene
        a_ns=s_ns=f_ns=yield_ns=polls=inside_ns=blocking_ns=0
        # The blocking Python fetch can keep the interpreter away from Kit
        # and the sensor writer while PhysX works. Only when a real exposure
        # is outstanding, let it progress during that same simulation.
        fetch_cpu=0
        fetch_parts=[]
        done=self.readback_done
        check=sim.check_results_scene
        if partition is not None:partition.metrics['rigid_begin_ns']=now()
        overlap=partition is not None and partition.overlap
        for j in range(n):
            if kick and j==n-1:partition.kick(self,k,fork)
            t0=now()
            if not apply(*params):raise RuntimeError('failed rigid force submission')
            t1=now()
            for a in self.parts:a.work+=a.increment
            if getattr(k,'rim_tracking',False):
                import rim_sound
                rim_sound.before(k,self,j,dt/n)
            simulate(k.scene_id,dt/n,k.t+j*dt/n)
            t2=now()
            if j==0:
                if partition is None:k.rods.concurrent.begin(k,dt)
                elif partition.offpan:partition.exchange(k)
                inside_ns=now()-t2
            elif overlap and (j==3 or (j==2 and kick)):
                # The PhysX scene is in flight. Both joins use only the
                # already submitted rod packet, never a pending rigid pose.
                try:
                    if j==2:partition.traction()
                    else:partition.projection()
                except BaseException:
                    fetch(k.scene_id)
                    raise
                inside_ns+=now()-t2
            # Release the GIL only during a pending Kit read and unfinished
            # simulation. On plate, coalesce up to eight scheduler round trips
            # into one interruptible yield. Charge the in-flight work against
            # its budget. The blocking fetch below remains mandatory.
            if not done.is_set() and not check(k.scene_id):
                start=now()
                if overlap:
                    polls+=1
                    budget=(890000 if j<2 else 380000)-(start-t2)
                    if budget>0:done.wait(budget*1.e-9)
                else:
                    for _ in range(8):
                        polls+=1
                        sleep(0)
                        if done.is_set() or check(k.scene_id) or now()-start>=600000:break
                yield_ns+=now()-start
            t_fetch=now()
            clock=cpu()
            fetch(k.scene_id)
            fetch_cpu+=cpu()-clock
            t3=now()
            if overlap and j==2:partition.metrics['third_fetch_ns']=t3
            if overlap and j==3:partition.metrics['fourth_fetch_ns']=t3
            blocking_ns+=t3-t_fetch
            fetch_parts.append((t2-t1,t3-t_fetch))
            a_ns+=t1-t0;s_ns+=t2-t1;f_ns+=t3-t2
        self.read()
        if partition is not None:partition.metrics['rigid_read_ns']=now()
        return dict(apply=a_ns,simulate=s_ns,fetch=f_ns,blocking_fetch=blocking_ns,fetch_cpu=fetch_cpu,simulate_fetch_ns=fetch_parts,overlap_work=inside_ns,read=now()-t3,cooperative_wait=yield_ns,checks=polls,force_rows=size or len(self.ids))

class Publication:
    def __init__(self):
        import carb.settings
        from omni.physxfabric import get_physx_fabric_interface
        from omni.physxfabric.bindings import _physxFabric as fb
        from omni.physx.bindings import _physx as pb
        self.settings=carb.settings.get_settings()
        self.pose_key=fb.SETTING_FABRIC_UPDATE_TRANSFORMATIONS
        self.keys=(pb.SETTING_UPDATE_TO_USD,pb.SETTING_UPDATE_VELOCITIES_TO_USD,
                   fb.SETTING_FABRIC_UPDATE_VELOCITIES,self.pose_key)
        for key in self.keys:self.settings.set_bool(key,False)
        self.settings.set_bool(fb.SETTING_FABRIC_ENABLED,True)
        self.fabric=get_physx_fabric_interface()
        self.readers=None
    def attach(self,sid):
        self.sid=sid
        self.fabric.attach_stage(sid)
    def closed(self):
        if any(self.settings.get_as_bool(key) for key in self.keys):
            raise RuntimeError('automatic output active during frozen exposure')
    def publish(self,k):
        self.settings.set_bool(self.pose_key,True)
        try:self.fabric.force_update(k.t,.0125 if k.t else 0.)
        finally:self.settings.set_bool(self.pose_key,False)
        self.closed()
    def snapshot(self,k):
        if self.readers is None:
            from usdrt import Usd,Rt
            self.stage=Usd.Stage.Attach(self.sid)
            self.readers=[Rt.Xformable(self.stage.GetPrimAtPath(part['path'])).GetFabricHierarchyWorldMatrixAttr()
                          for a in k.table.parts for part in a.r]
            if not all(self.readers):raise RuntimeError('missing rendered rigid body')
        # Renderer matrices are checked against the last *fetched* state, never
        # against a second live view that may be integrating the following input.
        return (np.concatenate([a.xyz for a in k.table.parts]),
                np.concatenate([a.rot.as_matrix() for a in k.table.parts]))
    def verify(self,snapshot):
        self.closed()
        pos,rot=snapshot
        rows=[a.Get() for a in self.readers]
        if not getattr(self,'scalar',False):
            try:
                mats=np.asarray(rows,dtype=float)
                if mats.shape!=(len(pos),4,4):self.scalar=True
            except (ValueError,TypeError):self.scalar=True
        if getattr(self,'scalar',False):
            mats=np.asarray([[[m[i][j] for j in range(3)] for i in range(4)] for m in rows])
        dx=float(np.max(abs(mats[:,3,:3]-pos)))
        dr=float(np.max(abs(mats[:,:3,:3].transpose(0,2,1)-rot)))
        if not (dx<1.e-5 and dr<2.e-5):raise RuntimeError(('rendered body disagrees with tensor',dx,dr))
        return dict(bodies=len(pos),max_xyz_m=dx,max_rotation=dr)
    def close(self):
        self.readers=None
        self.stage=None
        self.fabric.detach_stage()
