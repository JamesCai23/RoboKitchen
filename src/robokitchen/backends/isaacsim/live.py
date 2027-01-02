"""Interactive kitchen shared by the browser and appliance tasks. Import after Kit starts."""

import math
import time

import carb
import cv2
import numpy as np
import omni.physx
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdUtils
from pxr import UsdPhysics as P
from scipy.spatial.transform import Rotation

from robokitchen.scenes.kitchen.live import LiveKitchen

cv2.setNumThreads(1)
from robokitchen.data import asset_path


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
    tote_profile = "webbing"
    with_robot = False
    asset = None

    def __init__(self, app, *, adaptive_tote=False):
        self.adaptive_tote = adaptive_tote
        self.app = app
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

    def prepare(self, stage):
        """Optional session-only fixtures, before physics attachment."""

    independent = False

    def reset(self):
        self.idle_tote = None
        if self.generation:
            self.release()
            self.rgb.detach(self.rp)
            self.rp.destroy()
            self.tote = None
            self.sim.detach_stage()
            self.live = None
            self.cam = None
            self.op = None
            self.stage = None
            self.rgb = None
            self.rp = None
            self.ctx.close_stage()
            for _ in range(4):
                self.app.update()
        self.dial_pick = None
        self.generation += 1
        self.keys.clear()
        self.paused = False
        if self.asset is None:
            self.asset = asset_path("scenes/kitchen_01/scene.usda")
        if not self.ctx.open_stage(str(self.asset)):
            raise RuntimeError("Cannot open kitchen")
        stage = self.ctx.get_stage()
        self.stage = stage
        stage.SetEditTarget(stage.GetSessionLayer())
        if not self.with_robot:
            for p in list(stage.GetPrimAtPath("/World").GetChildren()):
                if p.GetName().startswith("robot_") or p.GetName() in (
                    "actuators",
                    "robot_collisions",
                ):
                    p.SetActive(False)
        # Retain the arm servos in robot episodes. Other joints remain passive.
        for p in stage.Traverse():
            if not p.IsA(P.Joint) or str(p.GetPath()).startswith("/World/actuators/"):
                continue
            for drive in ("linear", "angular"):
                a = p.GetAttribute("drive:" + drive + ":physics:stiffness")
                if a and a.HasAuthoredValueOpinion():
                    a.Set(0.0)
                    p.GetAttribute("drive:" + drive + ":physics:damping").Set(
                        14.0 if drive == "linear" else 0.035
                    )
        assert self.with_robot or not any(
            str(p.GetPath()).startswith("/World/robot_") for p in stage.Traverse()
        )
        if self.independent:
            self.substeps = 2
            self.prepare(stage)
        else:
            ps = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/physics"))
            ps.CreateEnableGPUDynamicsAttr(True)
            ps.CreateBroadphaseTypeAttr("GPU")
            ps.CreateSolverTypeAttr("TGS")
            tote = stage.GetPrimAtPath("/World/tote")
            mat = stage.GetPrimAtPath("/World/cloth_material")
            mat.GetAttribute("omniphysics:surfaceBendStiffness").Set(54.0)
            mat.GetAttribute("omniphysics:surfaceStretchStiffness").Set(55000.0)
            mat.GetAttribute("omniphysics:surfaceShearStiffness").Set(9100.0)
            tote.GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(
                26
            )
            tote.GetAttribute("physxDeformableBody:collisionIterationMultiplier").Set(2)
            tote.GetAttribute("physxDeformableBody:collisionPairUpdateFrequency").Set(1)
            from robokitchen.scenes.kitchen.tote import reinforce

            self.substeps = 2 if self.tote_profile == "webbing" else 1
            # Resolve external effort throughout TGS iterations, including the
            # interval where a slack strap becomes taut against a loaded tote.
            if self.tote_profile == "webbing":
                ps.CreateEnableExternalForcesEveryIterationAttr(True)
            self.tote = reinforce(stage, self.tote_profile)
            self.prepare(stage)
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
            self.app.update()
        self.sid = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        self.sim.attach_stage(self.sid)
        self.t = 0.0
        # Resolve packed groceries at a smaller step before the interactive clock.
        for _ in range(96):
            self.sim.simulate(1 / 360.0, self.t)
            self.sim.fetch_results()
            self.t += 1 / 360.0
        self.step(12)
        if self.adaptive_tote and self.tote_profile == "webbing":
            from .tote_idle import IdleTote

            self.idle_tote = IdleTote(self)
        self.rp = rep.create.render_product("/World/FreeCamera", (W, H))
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach(self.rp)
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=True)
        print("KITCHEN READY", self.generation, self.sid, flush=True)

    def settle_tote(self, seconds=14):
        """Optional viewer warmup. Every kitchen subsystem advances together."""
        if not self.idle_tote:
            return
        for _ in range(int(seconds * 10)):
            self.step(6)
            if self.idle_tote.sleeping:
                self.step(1)
                if self.idle_tote.sleeping:
                    break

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
        self.holding_straps = False
        self.selected = None
        self.force = 0.0
        self.travel = 0.0
        self.hit = None
        self.fixed = False

    def pose(self, path):
        x = self.eng.get_rigidbody_transformation(path)
        if not x.get("ret_val"):
            return None
        p, q = x["position"], x["rotation"]
        return np.array((p[0], p[1], p[2]), float), Rotation.from_quat(
            (q[0], q[1], q[2], q[3])
        )

    def pick(self, xy):
        self.release()
        hit = self.query.raycast_closest(
            self.eye.tolist(), self.ray(xy).tolist(), 8.0, True
        )
        from robokitchen.scenes.kitchen.tote import intersect

        direction = self.ray(xy)
        fabric = intersect(
            self.tote,
            self.eye,
            direction,
            hit["distance"] if hit.get("hit") else 8.0,
            region=True,
        )
        region = 0
        if fabric is not None:
            depth, region = fabric
            hit = {
                "hit": True,
                "rigidBody": "/World/tote_insert",
                "distance": depth,
                "position": self.eye + depth * direction,
            }
        if not hit.get("hit"):
            return
        path = hit.get("rigidBody") or hit.get("collision")
        if not path:
            return
        if path == "/World/tote" or path.startswith("/World/tote/"):
            path = "/World/tote_insert"
        if self.idle_tote:
            from .tote_idle import LOCAL

            if path in LOCAL:
                self.idle_tote.wake("pick")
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
        if self.selected == "tote_insert":
            # Gain for a loaded bag. Keep the actual insert mass and user force cap.
            mass = 1.5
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
        if self.selected == "tote_insert" and self.tote_profile == "webbing":
            if region:
                self.holding_straps = True
                self.hand_last = self.hand_points()
                self.hand_goal = self.hand_last[:2].copy()
                self.hand_offset = self.hand_goal - point
                # Take up the slack without teleporting either loop.
                self.hand_offset[:, 2] += np.maximum(
                    0.0, 0.53 + center[2] - self.hand_goal[:, 2]
                )
            # Use the same point for feedback and force, centred over both shoulder seams.
            virtual = center + R.apply([0.0, 0.0, 0.34])
            self.grab = (self.grab[0], self.grab[1], np.array([0.0, 0.0, 0.34]), mass)
            self.drag_offset = virtual - point
            point = virtual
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
        if self.holding_straps:
            diff = target + self.hand_offset - self.hand_goal
            self.hand_goal += diff * np.minimum(
                1.0,
                (0.55 * dt / self.substeps)
                / np.maximum(1.0e-8, np.linalg.norm(diff, axis=1, keepdims=True)),
            )
            self.handle_forces = self.move_grips(self.hand_goal, self.power)
            self.drag_force = self.handle_forces.sum(axis=0)
            self.force = float(np.linalg.norm(self.drag_force))
            self.travel = float(np.linalg.norm(anchor - self.initial))
            self.hit = self.hand_last[:2].mean(0).tolist()
            return
        bridled = path == "/World/tote_insert" and self.tote_profile == "webbing"
        if bridled:
            target += self.drag_offset
        v = (anchor - self.previous) * (self.substeps / dt)
        self.previous = anchor
        spring = 620.0 * mass
        force = spring * (target - anchor) - 30.0 * mass * v
        if bridled:
            force = 940.0 * (target - anchor) - 85.0 * v
        size = np.linalg.norm(force)
        force *= min(1.0, min(self.power, mass * 55) / max(size, 1.0e-8))
        self.drag_force = force
        self.force = float(np.linalg.norm(force))
        self.travel = float(np.linalg.norm(anchor - self.initial))
        self.hit = anchor.tolist()
        self.sim.apply_force_at_pos(
            self.sid,
            key,
            carb.Float3(*force.tolist()),
            # Original recordings used the sole even when the pick was high.
            carb.Float3(
                *(
                    p if path == "/World/tote_insert" and not bridled else anchor
                ).tolist()
            ),
            "Force",
        )

    def read(self, key):
        p, r = self.pose("/World/" + key)
        return p, r.as_matrix()

    def hand_points(self):
        from robokitchen.scenes.kitchen.tote import GRIPS

        return np.stack([self.read(name)[0] for name in (*GRIPS, "tote_insert")])

    def move_grips(self, targets, limit):
        from robokitchen.scenes.kitchen.tote import GRIPS, pull

        pts = self.hand_points()
        forces = pull(pts, self.hand_last, targets, limit, dt / self.substeps)
        self.hand_last = pts
        for name, f, pos in zip(GRIPS, forces, pts[:2]):
            self.sim.apply_force_at_pos(
                self.sid,
                PhysicsSchemaTools.sdfPathToInt("/World/" + name),
                carb.Float3(*f.tolist()),
                carb.Float3(*pos.tolist()),
                "Force",
            )
        return forces

    def apply_loads(self):
        """Session fixtures can refresh their external forces at every substep."""

    def step(self, n, *, before_substep=None):
        if self.control and time.monotonic() - self.held > 0.65:
            self.release()
        h = dt / self.substeps
        for i in range(n * self.substeps):
            if self.idle_tote and i % self.substeps == 0:
                self.idle_tote.update(external=before_substep is not None)
            if self.grab:
                self.apply()
            self.apply_loads()
            if before_substep is not None:
                before_substep()
            self.sim.simulate(h, self.t)
            self.sim.fetch_results()
            self.t += h
        if not self.independent:
            self.eng.update_transformations(False, True, True)
        self.live.update(self.read, n * dt, publish=not self.with_robot)

    def rgb_frame(self, *, wait=False):
        if self.independent:
            self.eng.update_transformations(False, True, True)
        self.cam_pose()
        rep.orchestrator.step(
            rt_subframes=1, delta_time=0.0, pause_timeline=True, wait_for_render=wait
        )
        image = self.rgb.get_data()
        if image.ndim != 3 or not image.size:
            return None
        self.frames += 1
        # Replicator owns the original buffer and may reuse it on the next tick.
        return image.copy()

    def frame(self):
        image = self.rgb_frame()
        return None if image is None else encode_frame(image)


def encode_frame(image):
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGBA2BGR), [cv2.IMWRITE_JPEG_QUALITY, 83]
    )
    if not ok:
        raise RuntimeError("Could not encode kitchen frame")
    return encoded.tobytes()
