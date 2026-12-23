"""Single-owner Kit runtime. Commands arrive via a user-private Unix datagram socket."""

import json, math, os, socket, struct, time, traceback
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

app = SimulationApp(
    dict(
        headless=True,
        active_gpu=int(os.environ["GPU"]),
        physics_gpu=0,
        multi_gpu=False,
        renderer="RayTracedLighting",
        extra_args=[
            "--/plugins/carb.tasking.plugin/threadCount=6",
            "--/plugins/omni.tbb.globalcontrol/maxThreadCount=6",
            "--/app/asyncRendering=false",
            "--/rtx/hydra/supportMultiTickRate=false",
            "--/renderer/multiGpu/enabled=false",
        ],
    )
)
import carb, cv2, omni.physx, omni.usd
import omni.replicator.core as rep
from pxr import Gf, PhysxSchema, PhysicsSchemaTools, UsdGeom, UsdPhysics as P, UsdUtils
from scipy.spatial.transform import Rotation

from robokitchen.scenes.kitchen.live import LiveKitchen

cv2.setNumThreads(1)
CACHE = Path(os.environ["RK_STATE"])
ASSET = Path(os.environ["ROBOKITCHEN_ASSETS"]) / "scenes/kitchen_01/scene.usda"
PRESETS = {
    "room": ([1.49, -3.84, 1.72], [-0.44, -0.54, 0.94]),
    "pantry": ([-0.73, -0.44, 1.39], [-0.96, 0.52, 1.03]),
    "prep": ([-0.3, -0.62, 1.8], [-0.26, 0.31, 0.914]),
    "terrace": ([-0.61, -0.75, 1.54], [0.0, -4.40, 1.23]),
    "freezer": ([-0.05, -2.38, 1.64], [-1.45, -1.99, 1.49]),
    "table": ([1.59, -3.14, 1.44], [0.99, -2.32, 0.91]),
    "stove": ([-0.20, -0.94, 1.38], [-1.43, -0.83, 0.965]),
    "sink": ([0.74, -0.94, 1.57], [0.62, 0.37, 0.971]),
    "fridge": ([0.86, -2.50, 1.20], [-1.36, -2.02, 0.98]),
    "drawers": ([0.98, -1.21, 1.07], [1.36, 0.06, 0.60]),
}
W, H = 1152, 648
dt = 1 / 60


class Kitchen:
    def __init__(self):
        self.ctx = omni.usd.get_context()
        self.sim = omni.physx.get_physx_simulation_interface()
        self.eng = omni.physx.get_physx_interface()
        self.query = omni.physx.get_physx_scene_query_interface()
        self.generation = 0
        self.frames = 0
        self.paused = False
        self.keys = set()
        self.selected = None
        self.power = 24.0
        self.camera("room")
        self.reset()

    def camera(self, name):
        eye, target = PRESETS[name]
        self.eye = np.array(eye, float)
        d = np.asarray(target) - self.eye
        self.yaw = math.atan2(d[0], d[1])
        self.pitch = math.atan2(d[2], np.linalg.norm(d[:2]))
        self.fov = 70.0 if name in ("room", "fridge") else 57.0
        self.view = name
        self.release()

    def basis(self):
        a, e = self.yaw, self.pitch
        right = np.array([math.cos(a), -math.sin(a), 0.0])
        f = np.array(
            [math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)]
        )
        return right, np.cross(right, f), f

    def ray(self, xy):
        r, u, f = self.basis()
        a = math.tan(math.radians(self.fov * 0.5))
        v = f + a * ((2 * xy[0] - 1) * r + (1 - 2 * xy[1]) * H / W * u)
        return v / np.linalg.norm(v)

    def reset(self):
        if self.generation:
            self.release()
            self.rgb.detach(self.rp)
            self.rp.destroy()
            self.sim.detach_stage()
            self.live = None
            self.cam = None
            self.op = None
            self.stage = None
            self.rgb = None
            self.rp = None
            self.ctx.close_stage()
            for _ in range(4):
                app.update()
        self.dial_pick = None
        self.generation += 1
        self.keys.clear()
        self.paused = False
        if not self.ctx.open_stage(str(ASSET)):
            raise RuntimeError("Cannot open kitchen")
        stage = self.ctx.get_stage()
        self.stage = stage
        stage.SetEditTarget(stage.GetSessionLayer())
        for p in list(stage.GetPrimAtPath("/World").GetChildren()):
            if p.GetName().startswith("robot_") or p.GetName() in (
                "actuators",
                "robot_collisions",
            ):
                p.SetActive(False)
        # The recorded robot is absent. Leave the limits and joint friction in place.
        for p in stage.Traverse():
            if not p.IsA(P.Joint):
                continue
            for drive in ("linear", "angular"):
                a = p.GetAttribute("drive:" + drive + ":physics:stiffness")
                if a and a.HasAuthoredValueOpinion():
                    a.Set(0.0)
                    p.GetAttribute("drive:" + drive + ":physics:damping").Set(
                        14.0 if drive == "linear" else 0.035
                    )
        assert not any(
            str(p.GetPath()).startswith("/World/robot_") for p in stage.Traverse()
        )
        ps = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/physics"))
        ps.CreateEnableGPUDynamicsAttr(True)
        ps.CreateBroadphaseTypeAttr("GPU")
        ps.CreateSolverTypeAttr("TGS")
        tote = stage.GetPrimAtPath("/World/tote")
        mat = stage.GetPrimAtPath("/World/cloth_material")
        mat.GetAttribute("omniphysics:surfaceBendStiffness").Set(54.0)
        mat.GetAttribute("omniphysics:surfaceStretchStiffness").Set(55000.0)
        mat.GetAttribute("omniphysics:surfaceShearStiffness").Set(9100.0)
        tote.GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(26)
        tote.GetAttribute("physxDeformableBody:collisionIterationMultiplier").Set(2)
        tote.GetAttribute("physxDeformableBody:collisionPairUpdateFrequency").Set(1)
        self.live = LiveKitchen(stage)
        for k in self.live.doors:
            self.live.free_door(k)
        self.cam = UsdGeom.Camera.Define(stage, "/World/FreeCamera")
        self.cam.CreateHorizontalApertureAttr(36.0)
        self.cam.CreateVerticalApertureAttr(20.25)
        self.cam.CreateClippingRangeAttr((0.012, 40.0))
        self.op = self.cam.AddTransformOp()
        self.cam_pose()
        for _ in range(4):
            app.update()
        self.sid = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        self.sim.attach_stage(self.sid)
        self.t = 0.0
        self.step(12)
        self.rp = rep.create.render_product("/World/FreeCamera", (W, H))
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach(self.rp)
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=True)
        print("KITCHEN READY", self.generation, self.sid, flush=True)

    def cam_pose(self):
        r, u, f = self.basis()
        m = Gf.Matrix4d(1.0)
        for i, v in enumerate((r, u, -f)):
            m.SetRow(i, Gf.Vec4d(*map(float, v), 0.0))
        m.SetRow(3, Gf.Vec4d(*map(float, self.eye), 1.0))
        self.op.Set(m)
        self.cam.CreateFocalLengthAttr(18.0 / math.tan(math.radians(self.fov * 0.5)))

    def release(self):
        self.turned = False
        self.control = None
        self.grab = None
        self.selected = None
        self.force = 0.0
        self.travel = 0.0
        self.hit = None
        self.fixed = False

    def pose(self, path):
        x = self.eng.get_rigidbody_transformation(path)
        if not x.get("ret_val"):
            return None
        return np.array(list(x["position"]), float), Rotation.from_quat(
            list(x["rotation"])
        )

    def pick(self, xy):
        self.release()
        hit = self.query.raycast_closest(
            self.eye.tolist(), self.ray(xy).tolist(), 8.0, True
        )
        if not hit.get("hit"):
            return
        path = hit.get("rigidBody") or hit.get("collision")
        if not path:
            return
        self.selected = path.split("/")[-1]
        self.fixed = True
        obj = self.stage.GetPrimAtPath(path)
        if (
            not obj
            or not obj.HasAPI(P.RigidBodyAPI)
            or obj.GetAttribute("physics:kinematicEnabled").Get()
        ):
            return
        pose = self.pose(path)
        if pose is None:
            return
        center, R = pose
        point = np.array(list(hit["position"]), float)
        mass = float(obj.GetAttribute("physics:mass").Get() or 1.0)
        self.live.free_door(self.selected)
        if self.selected in self.live.valves:
            if not self.paused:
                if self.selected in self.live.dials:
                    self.dial_pick = (self.frames, self.live.dials.index(self.selected))
                self.control = (self.selected, xy, self.live.targets[self.selected])
                self.fixed = False
                self.held = time.monotonic()
            return
        self.depth = float(hit["distance"])
        self.pointer = xy
        self.grab = (
            path,
            PhysicsSchemaTools.sdfPathToInt(path),
            R.inv().apply(point - center),
            mass,
        )
        self.previous = point
        self.initial = point
        self.fixed = False
        self.held = time.monotonic()

    def command(self, a):
        op = a[0]
        if op == "view":
            self.camera(a[1])
        elif op == "look":
            self.yaw += a[1]
            self.pitch = np.clip(self.pitch - a[2], -1.53, 1.53)
            self.view = "free"
        elif op == "keys":
            self.keys = set(a[1])
            self.keytime = time.monotonic()
        elif op == "wheel":
            if self.grab:
                self.depth = np.clip(self.depth + a[1], 0.16, 6.0)
                self.held = time.monotonic()
            else:
                self.eye -= self.basis()[2] * a[1]
                self.view = "free"
        elif op == "power":
            self.power = float(a[1])
        elif op == "valve" and not self.paused:
            self.live.set(a[1], a[2])
        elif op == "pick":
            self.pick(a[1:])
        elif op == "drag" and self.control:
            name, xy, start = self.control
            diff = 3.5 * (a[1] - xy[0] + xy[1] - a[2])
            self.held = time.monotonic()
            if abs(diff) > 0.045 or self.live.targets[name] != start:
                self.live.set(name, start + diff)
                self.turned = True
        elif op == "drag" and self.grab:
            self.pointer = a[1:]
            self.held = time.monotonic()
        elif op == "release":
            if self.control and not self.turned:
                name, _, start = self.control
                self.live.set(name, 0 if start > 0.05 else 0.85)
            self.release()
        elif op == "stop":
            self.release()
            self.keys.clear()
        elif op == "pause":
            self.paused = not self.paused
            self.release()
        elif op == "reset":
            self.reset()

    def move(self, delta):
        if self.keys and time.monotonic() - self.keytime > 0.6:
            self.keys.clear()
        k = self.keys
        if k:
            r, _, f = self.basis()
            v = (
                f * (("w" in k) - ("s" in k))
                + r * (("d" in k) - ("a" in k))
                + np.array([0.0, 0.0, ("e" in k) - ("q" in k)])
            )
            self.eye += (
                v
                * (1.75 if "shift" in k else 0.9)
                * delta
                / max(1.0, np.linalg.norm(v))
            )
            self.view = "free"
        self.eye = np.clip(self.eye, [-1.88, -4.24, 0.14], [1.81, 0.65, 2.53])

    def apply(self):
        if time.monotonic() - self.held > 0.65:
            self.release()
            return
        path, key, local, mass = self.grab
        pose = self.pose(path)
        if pose is None:
            self.release()
            return
        p, R = pose
        anchor = p + R.apply(local)
        target = self.eye + self.ray(self.pointer) * self.depth
        v = (anchor - self.previous) / dt
        self.previous = anchor
        spring = 620.0 * mass
        force = spring * (target - anchor) - 30.0 * mass * v
        size = np.linalg.norm(force)
        force *= min(1.0, min(self.power, mass * 55) / max(size, 1.0e-8))
        self.force = float(np.linalg.norm(force))
        self.travel = float(np.linalg.norm(anchor - self.initial))
        self.hit = anchor.tolist()
        self.sim.apply_force_at_pos(
            self.sid,
            key,
            carb.Float3(*force.tolist()),
            carb.Float3(*anchor.tolist()),
            "Force",
        )

    def read(self, key):
        p, r = self.pose("/World/" + key)
        return p, r.as_matrix()

    def step(self, n):
        if self.control and time.monotonic() - self.held > 0.65:
            self.release()
        for _ in range(n):
            if self.grab:
                self.apply()
            self.sim.simulate(dt, self.t)
            self.sim.fetch_results()
            self.t += dt
        self.eng.update_transformations(False, True, True)
        self.live.update(self.read, n * dt)

    def frame(self):
        self.cam_pose()
        rep.orchestrator.step(
            rt_subframes=1, delta_time=0.0, pause_timeline=True, wait_for_render=False
        )
        image = self.rgb.get_data()
        if image.ndim != 3 or not image.size:
            return None
        ok, encoded = cv2.imencode(
            ".jpg",
            cv2.cvtColor(image, cv2.COLOR_RGBA2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 83],
        )
        if not ok:
            return None
        self.frames += 1
        return encoded.tobytes()


def run():
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    target = CACHE / "input.sock"
    target.unlink(missing_ok=True)
    sock.bind(str(target))
    sock.setblocking(False)
    st = carb.settings.get_settings()
    for k, v in [
        ("post/aa/op", 3),
        ("post/dlss/execMode", 2),
        ("indirectDiffuse/enabled", True),
        ("ambientOcclusion/enabled", True),
    ]:
        st.set("/rtx/" + k, v)
    env = Kitchen()
    lastwall = last = time.monotonic()
    active = last + 8.0
    lastreset = last
    fps = 0.0
    accum = 0.0
    idle_seconds = max(20.0, float(os.environ.get("RK_IDLE_SECONDS", "300")))
    while app.is_running():
        start = time.monotonic()
        for _ in range(96):
            try:
                data = sock.recv(1024)
            except BlockingIOError:
                break
            active = start + 3.0
            cmd = json.loads(data)
            if cmd[0] == "reset":
                if start - lastreset < 5:
                    continue
                lastreset = start
            try:
                env.command(cmd)
            except Exception:
                if cmd[0] == "reset":
                    raise
                env.release()
                traceback.print_exc()
        if start > active + idle_seconds:
            print("Session idle, releasing GPU", flush=True)
            return
        if start > active:
            env.release()
            env.keys.clear()
            time.sleep(0.08)
            last = time.monotonic()
            continue
        elapsed = min(0.11, start - last)
        last = start
        env.move(elapsed)
        if not env.paused:
            accum += elapsed
            steps = min(5, int(accum / dt))
            accum %= dt
            env.step(steps)
        frame = env.frame()
        if frame:
            fps = (
                0.88 * fps + 0.12 / max(1 / 18, start - lastwall)
                if start - lastwall < 1.0
                else 0.0
            )
            info = dict(
                seq=env.frames,
                gen=env.generation,
                sim=round(env.t, 3),
                view=env.view,
                paused=env.paused,
                eye=env.eye.round(3).tolist(),
                yaw=round(env.yaw, 4),
                pitch=round(env.pitch, 4),
                fps=round(fps, 1),
                name=env.selected,
                fixed=env.fixed,
                force=round(env.force, 3),
                travel=round(env.travel, 4),
                power=env.power,
                appliances=env.live.stats,
                dial_pick=env.dial_pick,
                at=time.time(),
            )
            header = json.dumps(info, allow_nan=False, separators=(",", ":")).encode()
            path = CACHE / "frame.tmp"
            path.write_bytes(struct.pack("!I", len(header)) + header + frame)
            path.replace(CACHE / "frame")
        lastwall = start
        time.sleep(max(0.001, 1 / 18 - time.monotonic() + start))


if __name__ == "__main__":
    try:
        run()
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()
