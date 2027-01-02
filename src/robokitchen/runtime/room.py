"""Single-stage, joint-only ALOHA host. Import after Kit has started."""
from pathlib import Path
import importlib.util, json, math, os, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import omni.physx, omni.usd
import omni.replicator.core as rep
from pxr import UsdGeom as G, UsdPhysics as P, UsdUtils, PhysxSchema as X
from robokitchen.backends.isaacsim.arm import ArmKitchen
from robokitchen.data import asset_path

from . import clock
from .station import place

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

class Room(ArmKitchen):
    independent=True
    on_demand_visuals=True
    def __init__(self,app,root,task):
        self.root=root
        self.task=task
        self.station, self.physics, self.room, self.asset, self.payload = place(task, root)
        self.out=root/'evidence'/'robot';self.out.mkdir(parents=True)
        self.tick=0;self.t=0.;self.pcm=deque(maxlen=80)
        self._last_read=self._encoders=self._audio_pool=None
        self.ticks=[];self.sensor=None
        self.park = self.station["base_position_m"]
        self.heading = self.station["heading_rad"]
        self.layout=None;self.food=None;self.microphone=None
        super().__init__(app,parking=self.park,heading=self.heading)

    def _physical_reset(self, physics_scene):
        """Compose the published loose-object transforms before PhysX attaches."""
        for path, position in self.station.get("initial_positions_m", {}).items():
            prim = self.stage.GetPrimAtPath(path)
            if not prim or not prim.IsActive():
                raise RuntimeError(f"Missing movable object {path}")
            attr = prim.GetAttribute("xformOp:translate")
            original = attr.Get()
            if not np.allclose(original,position,atol=1e-8,rtol=0):
                attr.Set(type(original)(*position))
        for path, degrees in self.station.get("initial_yaw_deg", {}).items():
            body = G.Xformable(self.stage.GetPrimAtPath(path))
            if not body or not body.GetPrim().IsActive():
                raise RuntimeError(f"Missing movable object {path}")
            ops = [op for op in body.GetOrderedXformOps() if op.GetOpName() == "xformOp:rotateZ"]
            yaw = ops[0] if ops else body.AddRotateZOp()
            yaw.Set(float(degrees))
        # Flat rectangular supports need a continuous bearing surface under thin tools.
        for path in self.station.get("box_supports", ()):
            prim = self.stage.GetPrimAtPath(path)
            if not prim or not prim.IsA(G.Mesh) or not prim.HasAPI(P.CollisionAPI):
                raise RuntimeError(f"Missing support mesh {path}")
            P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("boundingCube")
        # Contact margins follow the installed colliders, including dynamic layers.
        for path, margin in self.station.get("contact_margins_m", {}).items():
            prim = self.stage.GetPrimAtPath(path)
            if not prim or not prim.IsActive() or not prim.HasAPI(P.CollisionAPI):
                raise RuntimeError(f"Missing contact surface {path}")
            rest, contact = margin["rest"], margin["contact"]
            if not (np.isfinite(contact) and 0 <= rest < contact):
                raise ValueError(f"Invalid contact offsets for {path}")
            collider = X.PhysxCollisionAPI.Apply(prim)
            collider.CreateContactOffsetAttr().Set(float(contact))
            collider.CreateRestOffsetAttr().Set(float(rest))
        # Resolve loaded arm joints before contact forces can split their anchors.
        solver = self.station["robot_solver"]
        for prim in self.stage.GetPrimAtPath("/World").GetChildren():
            if not prim.GetName().startswith("robot_") or not prim.HasAPI(P.RigidBodyAPI):
                continue
            body = P.RigidBodyAPI(prim)
            if not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
                continue
            rb = X.PhysxRigidBodyAPI.Apply(prim)
            for attr, minimum in (
                (rb.CreateSolverPositionIterationCountAttr(), solver["position_iterations"]),
                (rb.CreateSolverVelocityIterationCountAttr(), solver["velocity_iterations"]),
            ):
                if attr.Get() < minimum:
                    attr.Set(minimum)
        # Thin moving objects need swept contacts in addition to discrete overlap.
        swept = self.station.get("continuous_collision", ())
        if swept:
            physics_scene.CreateEnableCCDAttr(True)
            for name in swept:
                prim = self.stage.GetPrimAtPath(name)
                if not prim or not prim.IsActive() or not prim.HasAPI(P.RigidBodyAPI):
                    continue
                if not P.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get():
                    X.PhysxRigidBodyAPI.Apply(prim).CreateEnableCCDAttr(True)

    def reset(self):
        self.fabric=None
        if self.physics['use_fabric']:
            import carb
            from omni.physx.bindings import _physx as pb
            from omni.physxfabric import get_physx_fabric_interface
            from omni.physxfabric.bindings import _physxFabric as fb
            config=carb.settings.get_settings()
            switches=[(pb.SETTING_PHYSX_DISPATCHER,True),(pb.SETTING_NUM_THREADS,0),
                (pb.SETTING_UPDATE_TO_USD,False),(pb.SETTING_UPDATE_VELOCITIES_TO_USD,False),
                (fb.SETTING_FABRIC_ENABLED,True),(fb.SETTING_FABRIC_UPDATE_TRANSFORMATIONS,True),
                (fb.SETTING_FABRIC_UPDATE_VELOCITIES,False)]
            for name,value in switches:config.set(name,value)
            self.fabric=get_physx_fabric_interface()
            self.fabric_uploaded=0.
        if not self.ctx.open_stage(str(self.asset)):raise RuntimeError('could not open selected room')
        s=self.ctx.get_stage();self.stage=s
        s.SetEditTarget(s.GetSessionLayer())
        assert G.GetStageMetersPerUnit(s)==1 and G.GetStageUpAxis(s)=='Z'
        allowed=set(self.station["free_bodies"])
        if self.station["activate_robot"] or self.station["enable_robot_motion"]:
            for child in s.GetPrimAtPath('/World').GetAllChildren():
                robot = child.GetName().startswith("robot_")
                if self.station["activate_robot"] and (robot or child.GetName()=="actuators"):
                    child.SetActive(True)
                if self.station["enable_robot_motion"] and robot and child.HasAPI(P.RigidBodyAPI):
                    P.RigidBodyAPI(child).CreateKinematicEnabledAttr(False)
        for p in list(s.Traverse()):
            path=str(p.GetPath())
            if path.startswith('/World/robot_'):continue
            if p.IsA(P.Joint):
                joint=P.Joint(p)
                if any(str(t).startswith('/World/robot_')for rel in (joint.GetBody0Rel(),joint.GetBody1Rel()) for t in rel.GetTargets()):continue
            if p.HasAPI(P.RigidBodyAPI) and p.GetName() not in allowed:
                P.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
            if p.IsA(P.Joint) and p.GetParent().GetName() not in allowed and not (self.station["allow_joint_endpoints"] and any(t.name in allowed for rel in (P.Joint(p).GetBody0Rel(),P.Joint(p).GetBody1Rel()) for t in rel.GetTargets())):
                P.Joint(p).CreateJointEnabledAttr(False)
        mobile=asset_path(self.station['robot'])
        if not s.GetPrimAtPath('/World/robot_base'):
            s.GetSessionLayer().subLayerPaths.append(str(mobile))
        robot=s.GetPrimAtPath('/World/robot_base')
        if not robot or not robot.IsActive():raise RuntimeError('robot was not composed')
        scenes=[p for p in s.Traverse() if p.IsA(P.Scene)]
        if not scenes:scenes=[P.Scene.Define(s,self.station['physics_prim']).GetPrim()]
        assert len(scenes)==1
        P.Scene(scenes[0]).CreateGravityMagnitudeAttr(9.81)
        P.Scene(scenes[0]).CreateGravityDirectionAttr((0,0,-1))
        phys=X.PhysxSceneAPI.Apply(scenes[0])
        phys.CreateEnableGPUDynamicsAttr(False);phys.CreateBroadphaseTypeAttr('MBP')
        phys.CreateSolverTypeAttr('TGS')
        import carb
        self.eng.set_thread_count(0)
        for flag in ('/physics/updateToUsd','/physics/updateVelocitiesToUsd','/rtx/ecoMode/enabled'):
            carb.settings.get_settings().set_bool(flag,False)
        for flag in ('/app/hydraEngine/waitIdle','/app/renderer/waitIdle'):
            carb.settings.get_settings().set_bool(flag,True)
        self.sid=UsdUtils.StageCache.Get().Insert(s).ToLongInt()
        super().prepare(s)
        assert len(self.joints)==20
        self.adapter=load('en26_adapter_'+self.task,self.root/'adapter/behavior.py').Adapter(self)
        self.substeps = int(getattr(self.adapter,"substeps",1))
        self.steps_per_tick=int(getattr(self.adapter,"steps_per_tick",self.substeps*3))
        if self.steps_per_tick < 1:
            raise ValueError("No physical substeps")
        phys.CreateTimeStepsPerSecondAttr(20*self.steps_per_tick)
        self.adapter.install()
        self._physical_reset(phys)
        self.kitchen_clock=clock.install(self)
        for name in ['robot_base','robot_fl_link7','robot_fl_link8','robot_fr_link7','robot_fr_link8']:
            o=s.GetPrimAtPath('/World/'+name)
            assert o and o.IsActive() and not P.RigidBodyAPI(o).GetKinematicEnabledAttr().Get(),name
        if s.GetCompositionErrors():raise RuntimeError(str(s.GetCompositionErrors())[:512])
        self.cam=G.Camera.Define(s,'/World/PilotCamera')
        self.cam.CreateHorizontalApertureAttr(36.)
        self.cam.CreateVerticalApertureAttr(20.25)
        self.cam.CreateClippingRangeAttr((.012,40.))
        self.op=self.cam.AddTransformOp()
        self.fov=82.;self.cam_pose()
        for _ in range(6):self.app.update()
        if self.physics["attach"]:
            self.adapter.attach()
        else:
            self.sim.attach_stage(self.sid)
        if self.fabric is not None:
            if any(config.get(name)!=value for name,value in switches):raise RuntimeError('Fabric settings changed')
            self.fabric.attach_stage(self.sid)
            print("PHYSX FABRIC ATTACHED",self.sid,flush=True)
        self.adapter.start()
        self.rp=rep.create.render_product('/World/PilotCamera',(1152,648),render_vars=['LdrColor'])
        print('ROBOT ATTACHED',self.task,self.sid,self.park,self.heading,'solver',20*self.steps_per_tick,flush=True)
        measured=self.state()
        print('initial pose',measured['base_xy_yaw'],flush=True)
        self.encoder=np.asarray(measured['joint_positions'],float)
        self.harmonics=np.zeros(20);self.envelope=np.zeros(20)
        self.clock_samples=(np.arange(2400,dtype=float)+1)/48000.
        self.velocity_0=np.array(([.002]*6+[.00025]*2)*2+[.0004,.001,.001,.002])
        self.velocity_nominal=np.array(([1.5]*6+[.10]*2)*2+[.18,.30,.30,.60])
        self.motor_log=[]
        self._fade=np.minimum(1.,self.clock_samples/.006)
        self._audio_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='mast-sound')

    def read(self,key):
        pose=super().read(key)
        if self._last_read is not None:
            self._last_read[key]=pose
        return pose

    def state(self):
        # Harness.tick immediately asks for the same post-fetch encoders.
        # Copy only the finite public values. Do not let get_scene_state
        # attach the camera or other metadata to the stored reading.
        x=self._encoders
        if x is None:return super().state()
        return dict(x,joint_positions=x['joint_positions'][:],base_xy_yaw=x['base_xy_yaw'][:],
                    end_effectors={a:{b:list(c)for b,c in arm.items()}for a,arm in x['end_effectors'].items()})

    def _start_motor(self):
        # Only the caller touches PhysX and only after the last fetch.
        self._last_read=poses={}
        try:
            self._encoders=super().state()
        finally:
            self._last_read=None
        q=np.asarray(self._encoders['joint_positions'],float)
        base,U=self.base_pose()
        def location(key):
            if key in poses:return poses[key][0]
            return self.read(key)[0]
        sources=[location('robot_'+side+'_link'+str(i)) for side in ('fl','fr')for i in range(1,9)]
        sources.append(location('robot_lift'))
        sources.extend(base+U@np.array([-.03,y,.14])for y in (.13,-.13,0.))
        return self._audio_pool.submit(self._motor_wave,q,base,U,np.asarray(sources))


    def _motor_wave(self,q,base,U,sources):
        # A kinematic gear-mesh approximation. Use measured travel, not drive
        # requests. Propagation delay and attenuation depend on mast geometry.
        velocity=(q-self.encoder)*20
        self.encoder=q
        omega=np.maximum(0,np.abs(velocity)-self.velocity_0)
        loudness=np.minimum(1.,omega/self.velocity_nominal)**.65
        running=np.flatnonzero((loudness>0)|(self.envelope>0))
        if not len(running):return 0,None
        ears=base+(np.array([[.16,.043,1.64],[.16,-.127,1.64]])@U.T)
        waveform=np.zeros((2400,2))
        s=self.clock_samples
        for j in running:
            source=sources[j]
            d=np.linalg.norm(ears-source,axis=1).clip(.10)
            amp=self.envelope[j]+(loudness[j]-self.envelope[j])*self._fade
            cycles=58.+(225.+(j%4)*32.)*min(2.,omega[j]/self.velocity_nominal[j])
            angle=self.harmonics[j]+2*math.pi*cycles*s
            for channel in range(2):
                phase=angle-2*math.pi*cycles/343.*d[channel]
                waveform[:,channel]+=amp*(np.sin(phase)+.26*np.sin(2*phase))/(.4+d[channel])
            self.harmonics[j]=angle[-1]%(2*math.pi)
        self.envelope=loudness
        return int(len(running)),waveform*189.

    def _mix_pcm(self,track,ticket):
        count,signal=ticket.result()
        if not count:
            self.motor_log.append([self.tick,0,0,0]);return track
        data=track.astype(float)+signal
        self.motor_log.append([self.tick,count,float(np.abs(signal).max()),int(np.count_nonzero((data<-32768)|(data>32767)))])
        return np.clip(np.rint(data),-32768,32767).astype('<i2')

    def measure(self):
        row=self.adapter.measure()
        if not isinstance(row.get('physical'),dict):raise ValueError('physical snapshot unavailable')
        return row

    def step(self,n,*,before_substep=None):
        if n!=3 or before_substep is not None:raise ValueError('only one validated 20 Hz row at a time')
        start=time.monotonic_ns()
        self._encoders=None
        self.hits.clear()
        parts=[]
        mode=self.physics["integration"]
        if mode=="coupled":
            # The scene's coupled integrator owns all physical substeps in a control interval.
            mark=time.monotonic_ns()
            self.adapter.advance()
            parts.append([0,time.monotonic_ns()-mark,0])
            self.t+=.05
        else:
            dt=1./(20*self.steps_per_tick)
            steps = (self.adapter.durations() if self.physics["clock_subdivision"]=="durations"
                     else (dt for _ in range(self.steps_per_tick)))
            for dt in steps:
                if not math.isfinite(dt) or not 0<dt<=.05:
                    raise ValueError("Invalid integration interval")
                before=time.monotonic_ns()
                self.adapter.before(dt)
                startsim=time.monotonic_ns()
                if mode=="substep":
                    self.adapter.advance(dt)
                elif mode=="physx":
                    self.sim.simulate(dt,self.t)
                    self.sim.fetch_results()
                else:
                    raise ValueError("Unknown integration mode")
                fetch=time.monotonic_ns()
                self.t+=dt
                self.adapter.after(dt)
                parts.append([startsim-before,fetch-startsim,time.monotonic_ns()-fetch])
        self.tick+=1
        if abs(self.t-self.tick/20)>1e-6:raise RuntimeError('physics clock diverged')
        self.t=self.tick/20.
        ticket=self._start_motor()
        self.adapter.finish_tick()
        samples=np.asarray(self.adapter.audio())
        if samples.dtype!=np.int16 or samples.shape!=(2400,2):raise RuntimeError(('missing stereo',samples.shape))
        end=time.monotonic_ns()
        if self.sensor is not None and self.tick-self.sensor.last>=2:
            self.sensor.expose()
        # One barrier every tick, even without a camera. [2] records when
        # the main thread enters the exposure/mix stage. [3] includes drain.
        samples=self._mix_pcm(samples,ticket)
        self.pcm.append(samples.copy())
        self.ticks.append([self.tick,start,end,time.monotonic_ns(),int(np.max(np.abs(samples.astype(np.int32)))),np.sum(parts,axis=0).tolist()])

    def close(self):
        try:
            if self._audio_pool is not None:self._audio_pool.shutdown(wait=True)
            if self.sensor is not None:self.sensor.close()
            self.adapter.close()
            self.subscription=None
            self.rp.destroy()
            if self.fabric is not None:self.fabric.detach_stage()
            self.sim.detach_stage()
        finally:
            self.ctx.close_stage()
