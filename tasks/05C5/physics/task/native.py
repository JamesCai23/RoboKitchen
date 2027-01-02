import math
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdUtils,PhysxSchema
import omni.physx
import omni.physics.tensors as tensors
from .material import DT,OFF,WPOS
from .fixture import Drive, feedback_rotation, rotation_target
from .contacts import loads,rasp_step
from .scene import ROOT

def cross3(a,b):
    # Fixed length vectors on the same two measured lever arms.
    return np.array((a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]))

class Bodies:
    def __init__(self,scene):
        self.scene=scene
        self.sim=omni.physx.get_physx_simulation_interface()
        self.eng=omni.physx.get_physx_interface()
        self.eng.set_thread_count(0)
        self.sid=UsdUtils.StageCache.Get().Insert(scene.s).ToLongInt()
        ps=PhysxSchema.PhysxSceneAPI.Apply(scene.s.GetPrimAtPath('/World/physics'))
        ps.CreateEnableGPUDynamicsAttr(False);ps.CreateBroadphaseTypeAttr('MBP')
        self.sim.attach_stage(self.sid)
        self.sim.simulate(.00001,0.);self.sim.fetch_results()
        self.tensor=tensors.create_simulation_view('numpy',self.sid)
        self.tensor.set_subspace_roots('/')
        self.direct=getattr(self.tensor,"step",None)
        self.direct_steps=self.scene_steps=0
        self.all=self.tensor.create_rigid_body_view('/World/*')
        # Allocate/read entire native buffers first, including unrelated kitchen actors.
        all_x=self.all.get_transforms().copy()
        self.all.get_velocities().copy()
        self.all.get_masses().copy()
        self.allpaths=list(self.all.prim_paths)
        self.names=list(scene.bodies)
        self.feedback=Drive(len(self.names))
        self.ix=np.array([self.allpaths.index(ROOT+n) for n in self.names],np.int32)
        # The kitchen usually appends the controlled actors as one block.
        # Use the original gather/scatter if that order ever changes.
        start=int(self.ix[0])
        stop=start+len(self.ix)
        self.block=slice(start,stop) if np.array_equal(self.ix,np.arange(start,stop)) else self.ix
        self.idx={n:i for i,n in enumerate(self.names)}
        self.m=np.array([v[0] for v in scene.bodies.values()])[:,None]
        self.I=np.array([v[1] for v in scene.bodies.values()])[:,None]
        self.target=all_x[self.ix,:3].astype(float)
        self.angle=np.zeros(len(self.names));self.omega=0.
        self.reaction=np.zeros_like(self.target)
        self.drag_torque=0.
        self.tare=self.m.copy()
        self.commanded=self.m.copy()
        self.serving=np.zeros(4)
        self.inertia=np.repeat(self.I,3,axis=1)
        self.impacts=[]
        self.steps=0
        self.moment,self.support,self.drive,self.external,self.external_tau=[np.zeros_like(self.target) for _ in range(5)]
        self.on=np.ones(len(self.names),bool)
        self.cap=(self.m[:,0]*32.+2.)
        self.force=np.zeros((len(all_x),3),np.float32)
        self.torque=self.force.copy()
        # The NumPy tensor frontend otherwise rebuilds three descriptors and
        # casts the same indices on every substep. Only addresses are stable.
        # Never replace these owned arrays while their view is attached.
        self.indices=np.ascontiguousarray(self.ix,dtype=np.uint32)
        self.apply=self.all.apply_forces_and_torques_at_position
        self.buffers=(self.force,self.torque,None,self.indices,True)
        front=getattr(self.all,'_frontend',None)
        backend=getattr(self.all,'_backend',None)
        if getattr(front,'device',None)=='cpu' and hasattr(backend,'apply_forces_and_torques_at_position'):
            desc=front.get_tensor_desc
            self.apply=backend.apply_forces_and_torques_at_position
            self.buffers=(desc(self.force),desc(self.torque),None,desc(self.indices),True)
        self.since=0.;self.work=np.zeros(len(self.names))
        self.goal_angles=None
        self.read()

    def read(self,final=True):
        # Fancy indexing owns the controlled subset. Keep the full native
        # transform buffer for the hinges until the next simulate/fetch.
        self.transforms=self.all.get_transforms()
        state=self.transforms[self.block]
        if isinstance(self.block,slice):state=state.copy()
        self.state=state
        self.xyz=state[:,:3]
        self.rot=Rotation.from_quat(state[:,3:7]) if final else None
        self.vel=self.all.get_velocities()[self.block]
        if isinstance(self.block,slice):self.vel=self.vel.copy()
        if final:
            self.pos=dict(zip(self.names,self.xyz))
            self.v=dict(zip(self.names,self.vel))

    def set(self,n,target,tilt=0.):
        i=self.idx[n];self.target[i]=target;self.angle[i]=tilt

    def weigh(self,b):
        # Update native inertia and gravitational mass together. These persist
        # without any drive or external support during the release window.
        food,serving=loads(b)
        self.serving=serving
        target=self.tare.copy()
        for name,kg in food.items():target[self.idx[name],0]+=kg
        delta=np.flatnonzero(abs(target[:,0]-self.commanded[:,0])>1.e-10)
        if not len(delta):return
        native=self.ix[delta].copy()
        masses=self.all.get_masses().copy()
        masses.reshape(-1)[native]=target[delta,0]
        self.all.set_masses(masses,native)
        self.m[:,0]=self.all.get_masses().reshape(-1)[self.ix]
        if np.max(abs(self.m-target))>1.e-6:raise ArithmeticError('native mass readback')
        # Axisymmetric approximation except for the four separated glass loads.
        dm=(target-self.tare)[:,0]
        self.inertia[:]=self.I
        for name,r2 in [('Bowl',(.0019,.0019,.0026)),('Bar',(.00028,.00028,.00005)),
                        ('Spoon',(.00055,.0007,.00045)),('Whisk',(.00032,.00057,.00029)),
                        ('Blade',(.00038,.00057,.00019))]:
            j=self.idx[name]
            self.inertia[j]+=dm[j]*np.array(r2)
        pts=OFF+[0.,0.,.035]
        self.inertia[self.idx['Tray']]+=serving@(np.sum(pts**2,axis=1)[:,None]-pts**2+.00043)
        tensor=self.all.get_inertias().copy()
        tensor.reshape(-1,9)[np.ix_(native,[0,4,8])]=self.inertia[delta]
        self.all.set_inertias(tensor,native)
        self.commanded=target

    def pair(self,n,m,point,force):
        for name,F in ((n,force),(m,-force)):
            j=self.idx[name]
            self.reaction[j]+=F
            self.moment[j]+=np.cross(point-self.xyz[j],F)

    def step(self,b,rasp):
        self.weigh(b)
        steps=12 if rasp is not None or not self.on.all() else 6
        h=DT/steps
        self.steps=steps
        self.impacts=[]
        ia,ig,it=(self.idx[n] for n in ('Bar','Grater','Tray'))
        # No integration between the last fetch and the next input. A drive
        # command changes only the targets. Refresh after EVERY physics step.
        if self.goal_angles is None or not np.array_equal(self.goal_angles,self.angle):
            self.goal_angles=self.angle.copy()
            self.goal=rotation_target(Rotation.from_rotvec(np.column_stack((self.angle,self.angle*0,self.angle*0))))
        goal=self.goal
        w=self.idx['Whisk']
        self.feedback.configure(self)
        pair=(ia,ig) if rasp is not None else (-1,-1)
        upright=not self.angle.any()
        weighted_offset=self.serving@OFF
        loaded=bool(weighted_offset.any())
        need_matrix=loaded or rasp is not None
        if upright:goal=None
        self.feedback.velocity[0]=self.vel
        for k in range(steps):
            # Critically damped fixtures. Narrow normal-axis compliance for
            # loading the teeth without bottoming on the backing sheet.
            error,rot=feedback_rotation(self.state,goal,need_matrix)
            f,tau=self.feedback.command(self.state,self.vel,error,*pair)
            history=self.feedback.history[k]
            external=history[2]
            couples=history[3]
            external[:]=self.reaction
            couples[:]=self.moment
            # Opposite rotors on the force-driven housing. Return the remaining
            # reaction to the native body at the measured submerged wire centres.
            # Same locality test as Shafts.step, before allocating a rotation slice.
            if self.omega or b.shafts.omega or np.linalg.norm(self.xyz[w,:2]-WPOS[:2])<.09:
                rotor=self.rot[w] if self.rot is not None else Rotation.from_quat(self.state[w,3:7])
                resistance,yaw=b.shafts.step(b,self.omega,self.xyz[w],rotor,self.vel[w],h,k)
                if resistance.any():
                    external[w]+=resistance
                    couples[w]+=cross3(rotor.apply([0.,0.,.017]),resistance)
                couples[w,2]+=yaw
            # Read one matrix array from the current quaternion for both loads.
            if loaded:
                offset=rot[it]@weighted_offset
                couples[it,0]-=offset[1]*9.81
                couples[it,1]+=offset[0]*9.81
            if rasp is not None:
                rel,velocity,plane,ra,rg=self.feedback.tooth(ia,ig,it,self.state,self.vel,rot,OFF[rasp])
                load=rasp_step(b,rasp,rel,velocity,plane,h,k*h)
                tooth_force=rot[ig]@load
                external[ia]+=tooth_force
                external[ig]-=tooth_force
                couples[ia]+=cross3(ra,tooth_force)
                couples[ig]-=cross3(rg,tooth_force)
            history[:2]=self.feedback.commands
            self.force[self.block]=f+external
            self.torque[self.block]=tau+couples
            if not self.apply(*self.buffers):raise RuntimeError('native force application failed')
            # Same live solver and observation buffers for all substeps. Keep
            # the final scene fetch and the exact first step after a door drive.
            direct=self.direct is not None and k+1<steps and not (k==0 and getattr(self,'door_update',False))
            if direct:
                ok=self.direct(h)
                if ok is False:raise RuntimeError('failed tensor integration')
                self.direct_steps+=1
            else:
                self.sim.simulate(h,self.since)
                self.sim.fetch_results()
                self.scene_steps+=1
                self.door_update=False
            self.since+=h
            self.read(final=k==steps-1)
            self.feedback.velocity[k+1]=self.vel
            self.feedback.points[k]=self.xyz
        if rasp is not None:b.tops[rasp].emit()
        self.feedback.summarize(self,DT)

    def publish(self):
        # Publish poses for the live lens. Velocities are logged from the
        # same tensors and need no second copy into the USD session layer.
        self.eng.update_transformations(False,True,False)
        # The final fetch must expose the exact pose consumed by the live mesh.
        if not np.array_equal(self.state,self.all.get_transforms()[self.block]):
            raise RuntimeError('changed tensor pose while publishing')
        if not np.array_equal(self.vel,self.all.get_velocities()[self.block]):
            raise RuntimeError('changed tensor velocity while publishing')

    def record(self):
        return dict(bodies=self.names,application_m=self.xyz,velocity=self.vel,
                    direct_steps=self.direct_steps,scene_steps=self.scene_steps,
                    quaternion_xyzw=self.rot.as_quat(),substeps=self.steps,
                    applied_N=self.drive,net_external_N=self.force[self.ix],native_mass_kg=self.m[:,0],
                    tare_kg=self.tare[:,0],glass_food_kg=self.serving,weight_N=self.m[:,0]*9.81,
                    support_N=self.support,impact_events=self.impacts,material_moment_Nm=self.external_tau,
                    inertia_kg_m2=self.inertia,cap_N=self.cap,moment_Nm=self.torque[self.ix],
                    work_J=self.work,material_reaction_N=self.external,attached=self.on)

    def close(self): self.sim.detach_stage()
