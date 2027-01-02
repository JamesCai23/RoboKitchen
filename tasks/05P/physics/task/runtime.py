class Native:
    def __init__(self,app,t,root,out,kit):
        import omni.kit.app, omni.timeline
        from .camera_clock import CameraClock
        from concurrent.futures import ThreadPoolExecutor
        from usdrt import Usd as RtUsd, Rt
        self.fabric=kit.fabric
        timeline=omni.timeline.get_timeline_interface()
        timeline.pause();timeline.set_auto_update(False);timeline.set_current_time(0.)
        timeline.commit_silently()
        self.app=app
        self.ctx=omni.usd.get_context()
        self.source=root.parent/'references/runtime/scenes/kitchen_05/scene.usda'
        if not self.ctx.open_stage(str(self.source.resolve())):raise RuntimeError('kitchen_05')
        for _ in range(8):app.update()
        if 'rtx' not in self.ctx.get_attached_hydra_engine_names():
            omni.usd.create_hydra_engine('rtx',self.ctx)
            for _ in range(6):app.update()
        st=self.ctx.get_stage()
        assert U.GetStageUpAxis(st)=='Z' and U.GetStageMetersPerUnit(st)==1.
        self.st=st
        st.SetEditTarget(st.GetSessionLayer())
        sc=P.Scene.Define(st,'/World/physics')
        sc.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
        sc.CreateGravityMagnitudeAttr(9.81)
        opts=PX.PhysxSceneAPI.Apply(sc.GetPrim())
        opts.CreateEnableGPUDynamicsAttr(False)
        opts.CreateBroadphaseTypeAttr('MBP')
        opts.CreateSolverTypeAttr('TGS')
        # Only unloaded, stationary world hinges about the gravity axis
        # can start asleep. Retain dynamic simulation, joints and all colliders.
        sleeping=[]
        for prim in st.GetPrimAtPath('/World').GetChildren():
            if not prim.HasAPI(P.RigidBodyAPI):continue
            hinge=P.RevoluteJoint.Get(st,prim.GetPath().AppendChild('joint'))
            if not hinge or hinge.GetAxisAttr().Get()!='Z':continue
            if hinge.GetBody0Rel().GetTargets() or hinge.GetBody1Rel().GetTargets()!=[prim.GetPath()]:continue
            if not hinge.GetLowerLimitAttr().Get()<=0<=hinge.GetUpperLimitAttr().Get():continue
            if any('DriveAPI' in x for x in hinge.GetPrim().GetAppliedSchemas()):continue
            if list(U.Xformable(prim).GetXformOpOrderAttr().Get())!=['xformOp:translate']:continue
            body=P.RigidBodyAPI(prim)
            if any(body.GetVelocityAttr().Get()) or any(body.GetAngularVelocityAttr().Get()):continue
            body.CreateStartsAsleepAttr(True)
            sleeping.append(str(prim.GetPath()))
        paths,self.skins=scene(st,t,pictures(out/'materials'))
        from .deform import build,Surface
        kernel=build(root/'kit_runtime')
        self.board=kernel.board
        self.board_steps=0
        self.paths=paths
        self.normals=kernel.normals
        self.lattices={}
        for i in range(22):
            for j,(label,g,_,_,rev) in enumerate(inventory()[i][1]):
                mesh=U.Mesh.Get(st,paths[i]+'/'+label+'_'+str(j))
                normal=mesh.GetNormalsAttr()
                if normal.HasAuthoredValueOpinion():
                    rows,cols=g.shape[:2]
                    self.lattices[mesh.GetPointsAttr()]=(normal,rows,cols,-1 if rev else 1,
                                                        np.empty((rows*cols,3),np.float32))
        self.channel_mesh=[]
        self.last_cut={}
        for i in range(20):
            for j,(label,g,*_) in enumerate(inventory()[i][1]):
                if label.startswith('section'):continue
                mesh=U.Mesh.Get(st,paths[i]+'/'+label+'_'+str(j))
                self.channel_mesh.append((i,mesh.GetPointsAttr(),Surface(kernel,i,g.reshape(-1,3),t.C[i])))
        self.films=[]
        # Resolve bound juice as a thin layer on each newly exposed section.
        # There is no free stream or ballistic drop in this operation.
        for i in NW:
            for j,(label,g,*_) in enumerate(inventory()[i][1]):
                if not label.startswith('section'):continue
                side=int(label[-1])
                theta=angles(i//10)[i%10+side]
                n=A([-np.sin(theta),np.cos(theta),0])*(2*side-1)
                mesh=U.Mesh.Get(st,paths[i]+'/'+label+'_'+str(j))
                x=g.reshape(-1,3)-t.C[i]+t.C[i]
                self.films.append((i,mesh.GetPointsAttr(),Surface(kernel,i,x,t.C[i],n)))
        self.lastwet=np.zeros(N)
        for path in paths:
            rb=PX.PhysxRigidBodyAPI.Apply(st.GetPrimAtPath(path))
            rb.CreateSleepThresholdAttr(0.)
            rb.CreateAngularDampingAttr(0.)
            rb.CreateLinearDampingAttr(0.)
        cam=self.cam=U.Camera.Define(st,'/World/OrchardCamera')
        cam.CreateHorizontalApertureAttr(36.)
        cam.CreateVerticalApertureAttr(20.25)
        cam.CreateClippingRangeAttr((.007,30.))
        cam.CreateFocalLengthAttr(35.)
        self.cam_op=cam.AddTransformOp()
        self.look('overview')
        for _ in range(6):app.update()
        self.sim=omni.physx.get_physx_simulation_interface()
        self.eng=omni.physx.get_physx_interface()
        self.sid=UsdUtils.StageCache.Get().Insert(st).ToLongInt()
        from pxr import PhysicsSchemaTools
        self.scene_id=PhysicsSchemaTools.sdfPathToInt('/World/physics')
        self.eng.set_thread_count(0)
        self.sim.attach_stage(self.sid)
        self.fabric.attach_stage(self.sid)
        self.sim.simulate(.00001,0.)
        self.sim.fetch_results()
        self.time=.00001
        self.view=tensors.create_simulation_view('numpy',self.sid)
        # Complete global body tensor is initialized before actor filtering.
        self.all=self.view.create_rigid_body_view('/World/*')
        all_p=self.all.get_transforms().copy()
        all_v=self.all.get_velocities().copy()
        self.all.get_masses().copy()
        assert len(all_p)==77+N,('missing merged kitchen',len(all_p))
        print('global',all_p.shape,all_v.shape,flush=True)
        self.body=self.view.create_rigid_body_view('/World/Pome_*')
        self.order=A([paths.index(str(p)) for p in self.body.prim_paths])
        self.unsort=np.argsort(self.order)
        assert len(self.order)==N
        self.idx=np.arange(N,dtype=np.uint32)
        # Fixed-size native CPU tensors. Descriptors refer to these same
        # buffers until close, and forces are replaced on every substep.
        self.force=np.empty((N,3),np.float32)
        self.moment=np.empty_like(self.force)
        desc=self.body._frontend.get_tensor_desc
        self.inputs=(desc(self.force),desc(self.moment),None,desc(self.idx),True)
        self.apply_loads=self.body._backend.apply_forces_and_torques_at_position
        self.steps=0
        self.tensor_steps=0
        self.scene_steps=0
        self.direct=getattr(self.view,'step',None)
        self.room_handles=[PhysicsSchemaTools.sdfPathToInt(str(p)) for p in self.all.prim_paths if not str(p).startswith('/World/Pome_')]
        def sleep_count():
            return sum(self.sim.is_sleeping(self.sid,h) for h in self.room_handles)
        self.sleep_count=sleep_count
        print('CPU STEP',self.view.device_ordinal,'initial hinges',sleeping,'asleep',sleep_count(),flush=True)
        self.step_cost=np.zeros(3)
        native_mass=self.body.get_masses().copy().flatten()[self.unsort]
        self.read(t)
        print('native reset error',np.max(abs(t.p-t.reset)),'mass err kg',np.max(abs(native_mass-t.mass)),flush=True)
        assert abs(native_mass-t.mass).max()<.00001 and np.max(abs(t.p-t.reset))<.0001
        self.fabric_stage=RtUsd.Stage.Attach(self.sid)
        self.actor_matrices=[Rt.Xformable(self.fabric_stage.GetPrimAtPath(k)).GetFabricHierarchyWorldMatrixAttr() for k in paths]
        self.product=rep.create.render_product(str(cam.GetPath()),(1152,648),render_vars=['LdrColor'])
        self.product.hydra_texture.set_updates_enabled(True)
        self.annot=self.sample=[]
        import warp as wp
        self.wp=wp;self.buffers=[]
        for kind in ['rgb','distance_to_image_plane','instance_id_segmentation']:
            reader=rep.AnnotatorRegistry.get_annotator(kind,device='cuda:0',do_array_copy=False)
            reader.attach(self.product)
            self.sample.append(reader)
        rep.orchestrator.set_capture_on_play(False)
        self.fabric.force_update(self.time,DT)
        for _ in range(4):
            rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=True,wait_for_render=True)
        self.graph=CameraClock(rep,self.product,omni.kit.app.get_app())
        kit.configure_camera()
        for _ in range(6):self.graph.app.update()
        # Precompute only material-space basis functions. The measured
        # indentation and current cut depths continue to drive each mesh.
        cuticles={i:surface for i,attr,surface in self.channel_mesh if 'cuticle' in str(attr.GetPath())}
        self.elastic=[]
        for i,mesh,z in self.skins:
            f=i//10 if i<20 else i-18
            pos=z+t.C[i]
            radial=np.abs(pos[:,1])
            local=np.exp(-((pos[:,2]-.43*H[f])/.015)**2-(pos[:,0]/.018)**2)
            basis=np.sign(pos[:,1])*local*np.minimum(radial/.026,1.)
            self.elastic.append((f,mesh.GetPointsAttr(),z,basis,cuticles.get(i)))
        self.old_indent=False
        # All physics schemas are fixed at attachment. The only subsequent
        # USD edits are the optical camera and non-collider tissue vertices.
        # Keep those edits out of PhysX's inbound Fabric change listener.
        # Native rigid reads, force submission and outbound Fabric stay live.
        self.tracked=not self.sim.is_change_tracking_paused()
        if self.tracked:self.sim.pause_change_tracking(True)
        # Initialize dynamic mesh resources with their exact rest vertices.
        # No altered poses, load, simulated time or recorded frames here.
        from pxr import Sdf
        with Sdf.ChangeBlock():
            for _,attr,surface in self.channel_mesh+self.films:
                attr.Set(Vt.Vec3fArray.FromNumpy(surface.previous))
            for _,attr,z,_,surface in self.elastic:
                if surface is None:attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(z,'f')))
        self.previous=None
        self.previous_delivery_count=None
        self.frame_index=0
        for key,j in [(key,0) for key in views]+[('channel',65),('channel',144),('channel',166),('channel',65),('overview',0)]:
            self.look(key,j)
            for _ in range(2):self.graph.capture(self)
            a,d,warmup_ids,l=self.read_planes()
            assert a.any() and np.isfinite(d).any() and warmup_ids.any()
        # Preflight the points + normals path at actual rest, with the target
        # optics. No integration, future state, or evidence buffers are used.
        # Settle texture/material loads and the dynamic geometry pipeline now.
        import carb
        load_keys=('/rtx/materialDb/syncLoads','/rtx/hydra/materialSyncLoads','/omni/kit/plugin/syncUsdLoads')
        settings=carb.settings.get_settings()
        for k in load_keys:settings.set_bool(k,True)
        self.look('fan')
        with Sdf.ChangeBlock():
            for _,attr,surface in self.channel_mesh+self.films:
                self.write_points(attr,surface.previous)
        preflight=[]
        for _ in range(16):
            stamp=time.monotonic()
            self.graph.capture(self)
            a,d,warmup_ids,_=self.read_planes()
            assert a.any() and np.isfinite(d).any() and warmup_ids.any()
            preflight.append(round(1e3*(time.monotonic()-stamp),2))
        while self.ctx.get_stage_loading_status()[2]:self.graph.app.update()
        for k in load_keys:settings.set_bool(k,False)
        print('FAN_RESET live surface grids',len(self.lattices),'ms',preflight,flush=True)
        assert np.array_equal(self.tf,self.body.get_transforms())
        self.pending=[]
        self.key=None
        mask=set(map(int,os.environ['RK_IO_MASK'].split(','))) if 'RK_IO_MASK' in os.environ else os.sched_getaffinity(0)
        from .meter import Calibrator
        self.calibrator=Calibrator()
        self.writer=ThreadPoolExecutor(max_workers=1,initializer=os.sched_setaffinity,initargs=(0,mask))
        self.writer.submit(time.monotonic).result()
        if 'RK_CONTROL_MASK' in os.environ:
            os.sched_setaffinity(0,set(map(int,os.environ['RK_CONTROL_MASK'].split(','))))
        if native_mass.shape!=(N,) or not np.allclose(native_mass,t.mass,atol=1.e-5):raise RuntimeError('native mass ledger')
        save(out/'actors.json',dict(paths=paths,mass_kg=native_mass,inertia_kg_m2=t.I,offset_m=t.C,base=ORIGIN,axes=B,initial_xyz=t.p,
             source=str(self.source),dt=DT,seed=5251,kg_boundary='wet mass minus integrated vapour in ledger',gpu=os.environ.get('GPU'),
             room_count=len(all_p)-N,task_count=N,task_hz=240,room_hz=240,control_hz=20,calibration='USD pinhole, horizontal aperture 36 mm, texture sample centers 2.5+4k, depth along optical axis',numpy=np.__version__,python=sys.version))
    def read(self,t):
        self.tf=self.body.get_transforms().copy()
        pose=self.tf[self.unsort].astype(float)
        vel=self.body.get_velocities()[self.unsort].astype(float)
        t.p=(pose[:,:3]-ORIGIN)@B
        t.rot=B.T@Rot.from_quat(pose[:,3:]).as_matrix()
        t.v=vel[:,:3]@B
        t.om=vel[:,3:]@B
    def write_points(self,attr,points):
        # The caller's Sdf.ChangeBlock publishes a coherent pair. Sending
        # only positions makes RTX switch to generated smooth normals.
        normal,rows,cols,winding,buf=self.lattices[attr]
        if points.shape!=buf.shape or points.dtype!=np.float32 or not points.flags.c_contiguous:
            raise RuntimeError('unexpected tissue vertex layout')
        self.normals(rows,cols,winding,points.ctypes.data,buf.ctypes.data)
        attr.Set(Vt.Vec3fArray.FromNumpy(points))
        normal.Set(Vt.Vec3fArray.FromNumpy(buf))
    def geometry(self,t):
        deform=t.indent.max()>.000001
        if deform or self.old_indent:
            for f,attr,z,basis,surface in self.elastic:
                y=z.copy()
                y[:,1]-=basis*t.indent[f]
                points=np.ascontiguousarray(y,'f')
                if surface is not None:
                    if np.array_equal(surface.previous,points):continue
                    surface.previous[:]=points
                self.write_points(attr,points)
        self.old_indent=deform
        changed=set()
        tips={}
        for i in range(20):
            f=i//10
            if not t.damage[f,0]:continue
            tips[i]=tip=sleeve(t,i)
            inside=np.linalg.norm(tip[:2])<WALL and tip[2]<H[f]+.001
            state=(t.damage[f,0],bool(t.severed[f,0]),tip[2] if inside else None)
            if self.last_cut.get(i)!=state:changed.add(i)
            self.last_cut[i]=state
        for i,attr,surface in self.channel_mesh:
            if i not in changed:continue
            points=surface.changed_points(t,tips[i])
            if points is not None:self.write_points(attr,points)
        for i,attr,surface in self.films:
            if i not in changed and abs(self.lastwet[i]-t.wet[i])<2.e-8:continue
            if i not in tips:tips[i]=sleeve(t,i)
            points=surface.changed_points(t,tips[i])
            if points is not None:self.write_points(attr,points)
        self.lastwet=t.wet.copy()

# Last tick inclusive. Zero is an independent exposure of the actual reset.
