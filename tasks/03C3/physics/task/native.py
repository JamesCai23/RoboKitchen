import numpy as np
from scipy.spatial.transform import Rotation

from plan import ORIGIN,DT,CUPS,spoon_heading


def rigid_paths(scene):
    """Derive the two path sets from the composed session layer before attachment."""
    from pxr import UsdPhysics
    stage = scene.s
    if not UsdPhysics.Scene.Get(stage, scene.physics_path):
        raise RuntimeError(f"Missing USD physics scene at {scene.physics_path}")
    bodies = [str(p.GetPath()) for p in stage.Traverse()
              if p.HasAPI(UsdPhysics.RigidBodyAPI)
              and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()]
    actions = {f"/World/Action_{name}": name for name in scene.home}
    found = {p for p in bodies if p.startswith("/World/Action_")}
    if not actions or found != actions.keys():
        raise RuntimeError(f"Unexpected USD action bodies {sorted(found ^ actions.keys())}")
    for path in actions:
        prim = stage.GetPrimAtPath(path)
        if (not prim.IsActive() or UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
                or not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in prim.GetChildren())):
            raise RuntimeError(f"Expected dynamic body with contact geometry at {path}")
    return bodies, actions


def checked_view(world, pattern, paths):
    """The 6.0 tensor API can wrap a null C++ view on a failed match."""
    expected = set(paths)
    failures = []
    for query in (pattern, list(paths)):
        try:
            view = world.create_rigid_body_view(query)
            if getattr(view, "_backend", view) is None or not view.check():
                raise RuntimeError("missing or invalid PhysX view")
            actual = [str(p) for p in view.prim_paths]
            if view.count != len(expected) or len(actual) != view.count or set(actual) != expected:
                raise RuntimeError(f"count {view.count}, mismatched paths {sorted(set(actual) ^ expected)}")
            for field, data, width in (("pose", view.get_transforms(), 7),
                                       ("velocity", view.get_velocities(), 6),
                                       ("mass", view.get_masses(), 1)):
                if data.shape != (len(actual), width) or not np.isfinite(data).all():
                    raise RuntimeError(f"invalid {field} tensor {data.shape}")
            return view, actual
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            failures.append(str(exc))
    raise RuntimeError(f"PhysX could not bind {pattern} or its explicit USD paths {failures}")


class Mechanics:
    def __init__(self,scene,food,plan):
        from pxr import UsdUtils
        import omni.physx
        import omni.physics.tensors as tensors
        self.scene=scene;self.f=food;self.plan=plan
        bodies, actions = rigid_paths(scene)
        self.eng=omni.physx.get_physx_interface();self.sim=omni.physx.get_physx_simulation_interface()
        self.eng.set_thread_count(0)
        self.sid=UsdUtils.StageCache.Get().Insert(scene.s).ToLongInt()
        if not self.sim.attach_stage(self.sid) or self.sim.get_attached_stage() != self.sid:
            raise RuntimeError(f"Failed to attach live USD stage {self.sid}")
        self.t=0.;self.advance(.00001)
        self.world=tensors.create_simulation_view('numpy',self.sid)
        if not self.world.is_valid:
            raise RuntimeError(f"Invalid simulation view on stage {self.sid}")
        self.all_bodies, self.global_paths = checked_view(self.world, '/World/*', bodies)
        self.view, self.action_paths = checked_view(self.world, '/World/Action_*', actions)
        self.names = [actions[path] for path in self.action_paths]
        self.ids=np.arange(self.view.count,dtype=np.uint32)
        from pxr import PhysicsSchemaTools,UsdPhysics
        if [str(p.GetPath()) for p in scene.s.Traverse() if p.IsA(UsdPhysics.Scene)]!=[scene.physics_path]:
            raise RuntimeError("Expected one kitchen physics scene")
        self.scene_id=PhysicsSchemaTools.sdfPathToInt(scene.physics_path)
        self.steps=0
        self.readback=None
        self.tensor_only=False
        self.controller(scene)
        self.applied=[np.empty(self.force.shape,np.float32) for _ in range(2)]
        desc=self.view._frontend.get_tensor_desc
        self.submission=(desc(self.applied[0]),desc(self.applied[1]),None,desc(self.ids),True)
        self.read();food.issue(self.body)
        print('TENSORS',self.all_bodies.count,self.view.count, self.action_paths,flush=True)
    def controller(self,scene):
        self.masses=np.array([scene.mass[n] for n in self.names]);self.I=np.array([scene.inertia[n] for n in self.names])
        self.limits=np.maximum(.95,self.masses*70);self.torque_lim=np.maximum(.002,self.I*1800)
        self.pairs=[(self.names.index(f'Shell{i}0'),self.names.index(f'Shell{i}1')) for i in range(4)]
        self.lid=self.names.index('Lid');self.spoon=self.names.index('Spoon');self.omega=None
        self.bread=self.names.index('Bread0')
        self.cups=[(self.names.index(n),self.f.packing.groups[n]) for n in CUPS]
        self.committed=None
        self.work=np.zeros(len(self.names));self.force=np.zeros((len(self.names),3));self.torque=self.force.copy()
    def advance(self,h):
        self.sim.simulate(h,self.t);self.sim.fetch_results();self.t+=h
    def read(self):
        self.pose=self.view.get_transforms().astype(float);self.vel=self.view.get_velocities().astype(float)
        if not np.isfinite(self.pose).all() or not np.isfinite(self.vel).all():raise FloatingPointError('Nonfinite rigid-body tensor')
        self.pos=self.pose[:,:3]-ORIGIN;self.rot=Rotation.from_quat(self.pose[:,3:]);self.mat=self.rot.as_matrix()
        self.body={n:(p,r,v) for n,p,r,v in zip(self.names,self.pos,self.mat,self.vel)}
    def targets(self,tick):
        dst=[];angle=[];hold=[]
        for n in self.names:
            p,a,h=self.plan.target(n,tick,self.scene.home,self.f);dst.append(p);angle.append(a);hold.append(h)
        ypr=np.zeros((len(angle),3));ypr[:,1]=angle
        ypr[self.spoon,0]=spoon_heading(*self.plan.phase(tick)[:3])
        return np.asarray(dst),ypr,np.asarray(hold)
    def load(self):
        self.masses[self.spoon]=self.scene.mass['Spoon']+self.f.mass[self.f.caught].sum()
        self.masses[self.bread]=self.scene.mass['Bread0']+self.f.dip_load
        self.commit_masses()
    def commit_masses(self):
        current=self.masses[:,None].astype('f')
        if self.committed is None or not np.array_equal(self.committed,current):
            self.view.set_masses(current,self.ids)
            self.committed=current
    def tick(self,k):
        self.wait_s=0.
        label,arg,u,scale=self.plan.phase(k)
        a,ang,hold=self.targets(k);b,bng,_=self.targets(min(k+1,self.plan.total-1))
        speed=np.clip((b-a)/DT,-1.15,1.15)
        omega=(Rotation.from_euler('ZYX',bng)*Rotation.from_euler('ZYX',ang).inv()).as_rotvec()/DT
        omega=np.clip(omega,-7,7)
        self.f.events=[]
        self.f.leaf_impulse.fill(0)
        self.closure_Ns=0.;self.closure_sample=0
        self.lid_support_Ns=0.
        bread=self.bread
        food=self.f;food.impact=food.scrape=food.pour=food.evap_power=food.crack_event=0.
        for i,ids in self.cups:
            self.masses[i]=.065+food.mass[ids[food.bound[ids]]].sum()
        for i,(left,right) in enumerate(self.pairs):
            ids=food.egg_groups[i]
            fluid_mass=food.mass[ids[food.bound[ids]]].sum()
            for actor in (left,right):
                self.masses[actor]=self.scene.mass[self.names[actor]]+.5*fluid_mass
        self.load()
        h=DT/12
        # Previous post-fetch pose is also the start of the next pair.
        # No physics can advance on the paused camera timeline.
        rotations=Rotation.from_euler('ZYX', (ang[None]+(bng-ang)[None]*np.arange(6)[:,None,None]/6).reshape(-1,3))
        for j in range(6):
            desired=a+(b-a)*j/6
            err=(rotations[j*len(ang):(j+1)*len(ang)]*self.rot.inv()).as_rotvec()
            drive=self.masses[:,None]*(740*(desired-self.pos)+49*(speed-self.vel[:,:3])+[0,0,9.81])
            angvel=omega-self.vel[:,3:]
            torque=self.I[:,None]*(710*err+46*angvel)
            # Feed forward the measured wrist load within the existing
            # torque limit. The external torque remains after drive release.
            contact_torque=np.zeros_like(torque)
            contact_torque[self.spoon]=np.clip(food.moment,-.090,.090)
            contact_torque[bread]=np.clip(food.bread_moment,-.016,.016)
            torque-=contact_torque
            drive=np.clip(drive,-self.limits[:,None],self.limits[:,None])
            drive*=np.minimum(1.,self.limits/np.maximum(1e-9,np.linalg.norm(drive,axis=1)))[:,None]
            torque*=np.minimum(1.,self.torque_lim/np.maximum(1e-9,np.linalg.norm(torque,axis=1)))[:,None]
            drive[~hold]=0;torque[~hold]=0;self.force=drive.copy();self.torque=torque.copy()
            for idx,(l,r) in enumerate(self.pairs):
                span=self.pos[r]-self.pos[l]
                extension=np.linalg.norm(span)-.020
                if not food.opened[idx] and extension>0:
                    n=span/np.linalg.norm(span);spring=min(.50,35*extension)*n
                    drive[l]+=spring;drive[r]-=spring
                    food.fracture_work[idx]+=max(0.,np.dot(spring,self.vel[r,:3]-self.vel[l,:3]))*2*h
            torque+=contact_torque
            drive[self.spoon]+=np.clip(food.drag,-3,3)
            drive[bread]+=np.clip(food.bread_force,-.5,.5)
            self.work+=np.sum(self.force*self.vel[:,:3]+self.torque*self.vel[:,3:],axis=1)*2*h
            i=self.lid
            seated=.056<self.pos[i,2]<.071 and np.linalg.norm(self.pos[i,:2])<.013
            incoming_z=float(self.vel[i,2])
            self.integrate_pair(drive,torque,h)
            self.read()
            # Residual vertical momentum across the two PhysX substeps.
            # Subtract gravity and the actual bounded servo impulse. Only
            # the incoming part of contact can excite the lid resonance.
            if seated:
                vz=float(self.vel[i,2])
                impulse=max(0.,self.masses[i]*(vz-incoming_z+9.81*2*h)-drive[i,2]*2*h)
                self.lid_support_Ns+=impulse
                strike=min(impulse,self.masses[i]*max(0.,-incoming_z))
                if strike>self.closure_Ns and strike>.00045:
                    self.closure_Ns=strike
                    self.closure_sample=j*400+200
            if j%2==1:
                food.step(self.body,4*h,scale,label)
                if food.events or food.caught.any() or food.dip_load:self.load()
    def fence(self):
        if self.readback is None:return 0.
        import time
        start=time.monotonic()
        self.readback.result()
        self.readback=None
        return time.monotonic()-start

    def integrate_pair(self,drive,torque,h):
        # Persistent descriptors refer to the two exact same float32 buffers.
        # No forces are applied at the render poses. Every substep drives
        # the one attached CPU PhysX world using the measured feedback.
        self.applied[0][:]=drive
        self.applied[1][:]=torque
        for _ in range(2):
            if not self.view._backend.apply_forces_and_torques_at_position(*self.submission):
                raise RuntimeError('PhysX rejected external load')
            # Through the next shutter use synchronous tensor steps on the
            # same CPU scene, including step 12. Feedback and heat are still
            # evaluated after that step. Shutter.publish force-updates the
            # actual PhysX Fabric and checks every body against this tensor.
            if self.steps%12==11 and not self.tensor_only:
                # Scene callbacks and Fabric can only run past the previous
                # readback and its independent world-transform check.
                self.wait_s+=self.fence()
                self.sim.simulate_scene(self.scene_id,h,self.t)
                self.sim.fetch_results_scene(self.scene_id)
            else:
                # Direct synchronous PhysX tensor step including fetch.
                if self.world.step(h) is False:raise RuntimeError('PhysX tensor step failed')
            self.t+=h
            self.steps+=1
    def draw(self):
        # The caller publishes rigid poses from the attached PhysX fabric
        # after this USD food geometry update, before opening the shutter.
        self.scene.draw()
    def close(self):self.sim.detach_stage()
