import omni.physics.tensors as tensors
import omni.physx
from pxr import PhysxSchema, UsdUtils


class Solver:
    def __init__(self, s, gpu=False):
        self.stage = s
        if gpu:
            import carb

            carb.settings.get_settings().set_bool("/physics/suppressReadback", True)
        scene = PhysxSchema.PhysxSceneAPI.Apply(s.GetPrimAtPath("/World/physics"))
        scene.CreateEnableGPUDynamicsAttr(gpu)
        scene.CreateBroadphaseTypeAttr("GPU" if gpu else "MBP")
        scene.CreateSolverTypeAttr("TGS")
        self.sim = omni.physx.get_physx_simulation_interface()
        self.sid = UsdUtils.StageCache.Get().Insert(s).ToLongInt()
        self.sim.attach_stage(self.sid)
        self.t = 0.0
        self.step(dt=0.00001)
        self.view = tensors.create_simulation_view(
            "torch" if gpu else "numpy", self.sid
        )

    def step(self, n=1, dt=1 / 240):
        for _ in range(n):
            self.sim.simulate(dt, self.t)
            self.sim.fetch_results()
            self.t += dt

    def close(self):
        self.sim.detach_stage()

    def body(self, name):
        return self.view.create_rigid_body_view("/World/" + name)
