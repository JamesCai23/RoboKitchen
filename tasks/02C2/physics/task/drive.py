"""Closed-loop force fixtures. Only the PhysX solver writes rigid poses."""
import time
from kinematics import Orientations,collect,collect_inputs,finish_inputs
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
import omni.physx
from pxr import PhysicsSchemaTools, PhysxSchema
from robokitchen.backends.isaacsim.physics import Solver
from scene import B,PANS
from process import DT

UP=Rotation.identity()
from fixture import Fixture

class Drive(Fixture):
    def __init__(self,k):
        from threading import RLock
        self.scene_gate=RLock()
        self.k=k
        for n in [*k.parts,'knife','spoon','lid','sieve','extract','noodles','ladle','sesame']:
            PhysxSchema.PhysxContactReportAPI.Apply(k.s.GetPrimAtPath(k.paths[n])).CreateThresholdAttr(0.)
        self.solver=Solver(k.s);self.eng=omni.physx.get_physx_interface()
        from omni.physxfabric import get_physx_fabric_interface
        from usdrt import Rt,Usd
        self.scene_id=PhysicsSchemaTools.sdfPathToInt('/World/physics')
        self.fabric=get_physx_fabric_interface()
        self.fabric.attach_stage(self.solver.sid)
        self.stage=Usd.Stage.Attach(self.solver.sid)
        self.steps=self.reports=0
        self.view=self.solver.view.create_rigid_body_view(B+'*')
        self.attrs=[Rt.Xformable(self.stage.GetPrimAtPath(str(x))).GetFabricHierarchyWorldMatrixAttr() for x in self.view.prim_paths]
        self.names=[str(p).rsplit('/',1)[-1] for p in self.view.prim_paths]
        self.idx={n:i for i,n in enumerate(self.names)}
        self.indices=np.arange(len(self.names),dtype=np.uint32)
        assert set(self.names)==set(k.pose_ops)
        self.display_ops=[k.pose_ops[n] for n in self.names]
        self.published_matrices=None
        self.targets={};self.work=defaultdict(float);self.hits={};self.actors={};self.loads={}
        # Populate immutable actor names before any concurrent publication.
        # Never ask the USD stage to resolve a new contact pair in the hot loop.
        from pxr import UsdPhysics
        for prim in k.s.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI):
                path=str(prim.GetPath())
                token=PhysicsSchemaTools.sdfPathToInt(path)
                restored=str(PhysicsSchemaTools.intToSdfPath(token))
                if restored!=path:raise ValueError((path,restored))
                self.actors[token]=path.rsplit('/',1)[-1]
        self.sub=self.solver.sim.subscribe_contact_report_events(self.contact)
        self.saved=[];self.compare=None;self.checks=0;self.splitting=False
        self.contact_inputs={'lid','knife'}|{n for n in k.parts if n.startswith('crushed_peanuts')}
        self.report_s=0.;self.pair_cache={};self.cost={}
        self.tracked=False
        self.recorded_contacts=0
        print('RAMEN_CPU',self.solver.view.device_ordinal,len(self.names),'bodies',flush=True)
        self.pos=dict(k.home);self.rot=Orientations(k.home);self.vel={n:np.zeros(6) for n in k.home}
        self.read()

    def freeze_collision_schema(self):
        # All rigid colliders, inertias and physics materials already exist.
        # Later scene edits are optical only. Keep the outbound Fabric,
        # six native fetches and every contact callback fully live.
        sim=self.solver.sim
        self.tracked=not sim.is_change_tracking_paused()
        if self.tracked:sim.pause_change_tracking(True)

    def contact(self,headers,data):
        start=time.monotonic()
        self.reports+=1
        if self.splitting:
            try:collect_inputs(self,headers,data,PhysicsSchemaTools.intToSdfPath)
            except BaseException as exc:self.contact_error=exc
        else:collect(self,headers,data,PhysicsSchemaTools.intToSdfPath)
        self.report_s+=time.monotonic()-start

    def read(self):
        p=self.view.get_transforms();v=self.view.get_velocities()
        self.tf=p.copy()
        self.pos.update(zip(self.names,p[:,:3].astype(float)))
        self.vel.update(zip(self.names,v.astype(float)))
        self.rot.read(self.names,self.idx,self.tf[:,3:7])

    def finish_contacts(self):
        start=time.monotonic()
        count=finish_inputs(self)
        self.cost.update(overlapped_contact_s=time.monotonic()-start,
                         overlapped_points=count,contact_readbacks=self.checks)
    def tick(self,p):
        if self.saved or self.compare is not None:raise RuntimeError('pending prior contact batch')
        self.contact_error=None
        self.splitting=any(p.food[n]['where'] in ('left','right') for n in p.grain_contacts)
        p.finish_contacts=self.finish_contacts if self.splitting else None
        if self.splitting and self.checks<2:
            # Exact first two batches, including the in-callback reference.
            from types import SimpleNamespace
            self.compare=SimpleNamespace(pair_cache=self.pair_cache,actors=self.actors,hits={},recorded_contacts=0)
        t0=time.monotonic()
        force,torque=self.forces(p)
        self.hits.clear();self.report_s=0.;self.recorded_contacts=0
        # Full-view tensors, sparse indices. Never wake a resting actor by
        # sending an identically zero wrench. Every nonzero load is retained.
        active=np.flatnonzero(np.any(force,axis=1)|np.any(torque,axis=1)).astype(np.uint32)
        # Bind the NumPy view once per control. The published tensor API
        # constructs the same three descriptors on each call. Their arrays
        # remain alive, contiguous and unchanged across all six fetches.
        sim=self.solver.sim
        send=self.view.apply_forces_and_torques_at_position
        args=(force,torque,None,active,True)
        if active.size and hasattr(self.view,'_frontend') and hasattr(self.view,'_backend'):
            desc=self.view._frontend.get_tensor_desc
            send=self.view._backend.apply_forces_and_torques_at_position
            args=(desc(force),desc(torque),None,desc(active),True)
        simulate,fetch=sim.simulate_scene,sim.fetch_results_scene
        t1=time.monotonic()
        apply_s=simulate_s=fetch_s=0.
        # One guard protects the entire native step including callback
        # execution and the final pose fetch from any USD writes.
        with self.scene_gate:
            for substep in range(6):
                a=time.monotonic()
                if active.size and not send(*args):raise RuntimeError('Physical load rejected')
                b=time.monotonic()
                simulate(self.scene_id,DT/6,self.solver.t)
                c=time.monotonic()
                fetch(self.scene_id)
                if self.contact_error is not None:raise self.contact_error
                apply_s+=b-a;simulate_s+=c-b;fetch_s+=time.monotonic()-c
                self.solver.t+=DT/6
                self.steps+=1
            t2=time.monotonic()
            self.read()
        self.cost=dict(load_s=t1-t0,physx_with_callbacks_s=t2-t1,callback_s=self.report_s,points=self.recorded_contacts,
                       apply_s=apply_s,simulate_s=simulate_s,fetch_s=fetch_s,active_loads=len(active),read_s=time.monotonic()-t2)

    def publish(self,tick):
        assert self.steps==6*tick
        self.fabric.force_update(self.solver.t,DT/6)
        if not np.array_equal(self.tf,self.view.get_transforms()):raise RuntimeError('Physical carrier drift')
        mats=np.asarray([x.Get() for x in self.attrs])
        err=np.linalg.norm(mats[:,3,:3]-self.tf[:,:3],axis=1).max()
        ang=np.max(abs(mats[:,:3,:3]-Rotation.from_quat(self.tf[:,3:7]).as_matrix().transpose(0,2,1)))
        if err>5e-5 or ang>5.e-4:raise RuntimeError(('Stale published body',err,ang))
        from pxr import Gf,Sdf
        # Copy the Fabric matrices just checked against the actual PhysX
        # fetch. The visible roots have no body, collision or joint API.
        changed=(np.ones(len(mats),bool) if self.published_matrices is None
                 else np.any(self.published_matrices!=mats,axis=(1,2)))
        with Sdf.ChangeBlock():
            for i in np.flatnonzero(changed):
                self.display_ops[i].Set(Gf.Matrix4d(*mats[i].ravel().tolist()))
        self.published_matrices=mats.copy()
        return dict(optical_writes=int(np.sum(changed)),substeps=self.steps,contact_callbacks=self.reports,max_position_m=float(err),max_rotation=float(ang))
    def close(self):
        if self.tracked:self.solver.sim.pause_change_tracking(False)
        self.sub=None
        self.stage=self.attrs=None
        self.fabric.detach_stage()
        self.solver.close()
