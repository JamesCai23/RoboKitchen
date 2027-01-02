"""PhysX owns all food and utensil transforms. Loads are renewed every 1/240 s."""
import numpy as np
from time import monotonic
from scipy.spatial.transform import Rotation
from .reach import HOMES,Z
from . import pinch, paper
from .feedback import Feedback,ForceBatch

def limited(v,limit):
    return v*np.minimum(1.,limit/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12))

class World:
    def __init__(self,scene):
        import omni.physx
        import omni.physics.tensors as tensors
        from pxr import UsdUtils,PhysxSchema as X,UsdPhysics as P
        from .scene import TOOLS,box
        s=scene.s;self.scene=scene
        # Tiny scene, host feedback on every substep. Keep collision detection
        # and solving on the host with the NumPy tensors. RTX remains on GPU.
        (physics,)=[p for p in s.Traverse() if p.IsA(P.Scene)]
        settings=X.PhysxSceneAPI.Apply(physics)
        settings.CreateEnableGPUDynamicsAttr(False)
        settings.CreateBroadphaseTypeAttr("SAP")
        settings.CreateSolverTypeAttr("TGS")
        for k in TOOLS:
            if k in ('skimmer','strainer','blot'):continue
            # Small inertial proxies. Knife/food use the cutting constitutive law,
            # gripper/food use friction-limited opposed surface tractions.
            # The two upright sticks have no horizontal crossbar at the tips.
            size=(.16,.003,.025) if k=='knife' else ((.004,.004,.010) if k=='sticks' else (.023,.023,.003))
            proxy=box(s,'/World/Tool_'+k+'/Inertia',(0,0,.02 if k=='knife' else .006),size,None,True,True)
            if k in ('knife','sticks'):
                pairs=P.FilteredPairsAPI.Apply(s.GetPrimAtPath('/World/Tool_'+k)).CreateFilteredPairsRel()
                pairs.SetTargets(['/World/Root_%02d'%i for i in range(len(scene.parts))])
        for i in range(len(scene.parts)):X.PhysxContactReportAPI.Apply(s.GetPrimAtPath('/World/Root_%02d'%i)).CreateThresholdAttr(0.)
        X.PhysxContactReportAPI.Apply(s.GetPrimAtPath('/World/Tool_blot')).CreateThresholdAttr(0.)
        # The 240 Hz commands consume the direct post-fetch tensors only.
        # Suppress redundant scene graph writes in fetch_results. sync() still
        # asks PhysX to publish poses AND velocities before every native frame.
        import carb.settings
        config=carb.settings.get_settings()
        self.writeback={}
        for key in ('/physics/updateToUsd','/physics/updateVelocitiesToUsd'):
            self.writeback[key]=config.get(key)
            config.set_bool(key,False)
        self.sim=omni.physx.get_physx_simulation_interface();self.eng=omni.physx.get_physx_interface()
        self.sid=UsdUtils.StageCache.Get().Insert(s).ToLongInt();self.sim.attach_stage(self.sid)
        self.t=0.;self.h=1/240
        # Cook the contact patch over a genuine mechanical step. A microsecond
        # bootstrap interpreted 0.1 mm of combined solver rest offset as
        # overlap to correct in 1 us, violently throwing the released load.
        # Preserve the solved pose and velocity. No post-attach pose edits.
        self.bootstrap_s=self.h
        self.sim.simulate(self.h,0.);self.sim.fetch_results()
        sv=tensors.create_simulation_view('numpy',self.sid)
        self.tool=sv.create_rigid_body_view('/World/Tool_*');self.food=sv.create_rigid_body_view('/World/Root_*')
        self.sv=sv
        # Net force views only. No pairwise point streams were consumed.
        self.contact=sv.create_rigid_contact_view('/World/Root_*')
        self.pad_sensor=sv.create_rigid_contact_view('/World/Tool_blot')
        self.paper_edges=[np.concatenate([h.simplices[:,[0,1]],h.simplices[:,[1,2]],h.simplices[:,[2,0]]]) for h in scene.hulls]
        self.fold_N=np.zeros(len(scene.parts))
        paths=['/World/Root_%02d'%i for i in range(len(scene.parts))]
        self.fi=np.array([self.food.prim_paths.index(k) for k in paths])
        self.ci=np.array([self.contact.sensor_paths.index(k) for k in paths]) if hasattr(self.contact,'sensor_paths') else self.fi
        self.names=[k.split('Tool_')[1] for k in self.tool.prim_paths]
        self.index={k:i for i,k in enumerate(self.names)}
        self.ids=np.arange(len(self.names),dtype=np.uint32)
        self.mass=self.tool.get_masses().reshape(-1,1).copy();self.inertia=self.tool.get_inertias().reshape(-1,3,3).copy()
        self.massfood=np.array([p['mass'] for p in scene.parts]);self.targets=np.array([HOMES[k] for k in self.names])
        self.orient=np.tile([0.,0.,0.,1.],(len(self.names),1))
        self.grip=None;self.gap=self.entry_gap=.05;self.cut=None;self.cutwork=0.;self.cutforce=0.;self.push=None
        self.padforce=0.;self.impulse=0.;self.fixture_work=0.;self.totalwork=0.
        self.hull=[p['hull'][h.vertices] for p,h in zip(scene.parts,scene.hulls)]
        self.axis=np.array([0.,1.,0.]);self.mid=0.;self.approach_margin=None
        self.squeeze=np.zeros(2);self.grip_error=0.;self.break_reason=None
        self.offset=np.zeros(3);self.traction_work=0.
        self.tare=self.mass.copy()
        self.contents=np.zeros_like(self.mass)
        self.material_force=np.zeros((len(scene.parts),3))
        self.food_ids=np.arange(self.food.count,dtype=np.uint32)
        self.read()
        from pxr import UsdGeom
        self.rigid_xforms=[UsdGeom.Xformable(s.GetPrimAtPath(path))
                           for path in paths+list(self.tool.prim_paths)]
    def read(self):
        if not hasattr(self,"feedback"):
            self.feedback=Feedback(self)
            # Keep the generic permutation for stages with differing body order.
            order=np.arange(len(self.massfood))
            self.food_rows=slice(None) if np.array_equal(self.fi,order) else self.fi
            self.contact_rows=slice(None) if np.array_equal(self.ci,order) else self.ci
        self.pose=self.food.get_transforms()[self.food_rows].astype(float,order='C');self.vel=self.food.get_velocities()[self.food_rows].astype(float,order='C')
        self.tp=self.tool.get_transforms().astype(float,order='C');self.tv=self.tool.get_velocities().astype(float,order='C')
        self.rot=Rotation.from_quat(self.pose[:,3:]).as_matrix()
        heights=[v@r[2] for r,v in zip(self.rot,self.hull)]
        self.low=self.pose[:,2]+[z.min() for z in heights]
        self.high=self.pose[:,2]+[z.max() for z in heights]
    def at(self,k):return self.tp[self.index[k],:3]
    def move(self,k,pos):self.targets[self.index[k]]=pos
    def turn(self,k,deg,axis='z'):self.orient[self.index[k]]=Rotation.from_euler(axis,deg,degrees=True).as_quat()
    def loads(self,m,seeds):
        # Superpose contents gravity and acceleration reaction on dry containers.
        for k,kg in m.stock.items():
            self.contents[self.index[k],0]=kg
        carried=3e-6*np.bincount(seeds.owner[seeds.owner>=0],minlength=len(m.m))
        added=m.free + m.oil + m.coat + carried - m.lost_water - (.0017*m.m-m.starch)
        self.live_mass=self.massfood+added
        self.material_force[:]=-9.81*added[:,None]*Z
        self.material_force+=m.drag
        self.material_force[:,2]+=m.buoyancy
    def step(self):
        self.fixture_work=0.;self.cutforce=0.;self.gripforce=np.zeros(3);self.padforce=0.
        self.squeeze=np.zeros(2);self.grip_error=0.;self.traction_work=0.
        net=np.zeros((len(self.massfood),3))
        self.fold_N.fill(0.)
        if not hasattr(self,'fluid_batch'):
            self.fluid_batch=ForceBatch(self.food,self.food_ids,np.empty_like(self.material_force,dtype='f'))
            self.tool_batch=ForceBatch(self.tool,self.ids,self.feedback.f32,self.feedback.t32)
        fluid=self.fluid_batch.f
        fluid[self.food_rows]=self.material_force
        apply_extra=np.any(fluid)
        fb=self.feedback
        fb.begin(self)
        if self.grip is not None:
            # Same full-size force planes and the same single active index as
            # the public frontend. Only descriptors persist across controls.
            idx=int(self.fi[self.grip])
            if not hasattr(self,'jaw_batch') or self.jaw_id!=idx:
                self.jaw_batch=ForceBatch(self.food,self.food_ids[idx:idx+1],
                                           np.zeros_like(fluid),np.zeros_like(fluid))
                self.jaw_id=idx
            jaw=self.jaw_batch
        self.engine_s=0.
        for sub in range(12):
            # read() already collected the exact post-fetch state of substep 12.
            if sub:
                p=self.tool.get_transforms();v=self.tool.get_velocities()
            else:
                p,v=self.tp,self.tv
            f,tor,_,drive=fb.tools(self,p,v)
            p,v=fb.p,fb.v
            if apply_extra:
                self.fluid_batch.send()
            if self.cut is not None:
                i=self.index['knife'];height,base,axis,pos=self.cut
                if base-.001<p[i,2]<height and abs(p[i,axis]-pos)<.006:
                    speed=max(0,-v[i,2]);load=min(9.,1.1+14*speed)
                    f[i,2]+=load;self.cutwork+=load*speed*self.h;self.cutforce=max(self.cutforce,load)
            if self.grip is not None:
                j=self.grip;i=self.index['sticks'];idx=int(self.fi[j])
                if sub:
                    pose=self.food.get_transforms()[idx].astype(float,order='C')
                    fv=self.food.get_velocities()[idx].astype(float,order='C')
                    rotation=Rotation.from_quat(pose[3:]).as_matrix()
                else:
                    pose,fv,rotation=self.pose[j],self.vel[j],self.rot[j]
                contact=pinch.traction(self,j,p[i,:3],v[i,:3],pose[:3],fv,rotation,drive)
                if contact is not None:
                    base,load,twist=contact
                    jaw.f[idx]=load
                    jaw.t[idx]=twist
                    jaw.send()
                    f[i]+=base-load;tor[i]-=twist;self.gripforce+=load/12
                    self.traction_work+=float((load@fv[:3]+twist@fv[3:])*self.h)
            if self.push is not None:
                j=self.push;i=self.index['sticks'];idx=int(self.fi[j])
                fp=self.food.get_transforms()[idx,:3];distance=fp-p[i,:3];d=np.linalg.norm(distance)
                if 0<d<.022:
                    load=limited(65*(.022-d)*distance/d,.32)
                    loads=np.zeros((self.food.count,3),dtype='f');loads[idx]=load;self.food.apply_forces_and_torques_at_position(loads,None,None,np.array([idx],'I'),True)
                    f[i]-=load
            # The load acts on the cup opposite its measured fixture effort.
            self.fixture_work+=fb.resolve()*self.h
            self.tool_batch.send()
            solve_start=monotonic()
            self.sim.simulate(self.h,self.t);self.sim.fetch_results();self.t+=self.h
            self.engine_s+=monotonic()-solve_start
            net+=self.contact.get_net_contact_forces(self.h)[self.contact_rows]/12
            if min(p[self.index['blot'],2],self.targets[self.index['blot'],2])<.992:
                self.padforce+=max(0.,float(self.pad_sensor.get_net_contact_forces(self.h)[0,2]))/12
        self.load_reaction=fb.load.copy()
        self.forces=fb.actuator.copy();self.totalwork+=self.fixture_work;self.net=net;self.read()
        # The fold has no other supporting fixture. Resolve the measured
        # reaction only when exactly one real upper patch is touching it.
        if self.padforce>.001:
            pad=self.at('blot')
            candidates=np.flatnonzero((self.high>=pad[2]-paper.FOLD[2]-.0016)&
                                      (np.linalg.norm(self.pose[:,:2]-pad[:2],axis=1)<.064))
            active=[i for i in candidates if abs(pad[2]-paper.FOLD[2]-paper.footprint_top(self,i,pad[:2]))<.0016]
            if len(active)==1:self.fold_N[active[0]]=self.padforce
        self.impulse=float(np.sum(np.linalg.norm(self.vel[:,:3],axis=1)*np.linalg.norm(net,axis=1))*.05)
    def publication_error(self):
        # Roots and utensils are direct children of the identity World prim.
        # Witness same-step publication without writing a single body pose.
        stage=np.stack([np.asarray(a.GetLocalTransformation()) for a in self.rigid_xforms])
        bodies=np.vstack((self.pose,self.tp))
        err=np.max(np.abs(stage[:,3,:3]-bodies[:,:3]))
        basis=Rotation.from_quat(bodies[:,3:]).as_matrix()
        rot=np.max(np.abs(stage[:,:3,:3].transpose(0,2,1)-basis))
        return dict(max_translation_component_m=float(err),max_basis_component=float(rot))
    def sync(self):
        self.eng.update_transformations(False,True,True)
        for sign,j in zip([-1,1],self.scene.jaws):
            offset=tuple(map(float,self.axis*(self.mid+sign*self.gap/2)))
            if self.scene.cache.changed(('jaw',sign),offset):
                if self.scene.pending_view is None:j.Set(offset)
                else:self.scene.pending_view.append((j,offset))
    def close(self):
        self.sim.detach_stage()
        import carb.settings
        config=carb.settings.get_settings()
        for key,value in self.writeback.items():
            if value is None:config.destroy_item(key)
            else:config.set_bool(key,value)
