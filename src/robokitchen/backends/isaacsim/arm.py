"""Session-local robot fixture. All exposed coordinates use robot_base or episode odometry."""

import math

import numpy as np
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdPhysics
from scipy.spatial.transform import Rotation

from .live import Kitchen


def joint_frame(joint, index):
    q = joint.GetAttribute(f"physics:localRot{index}").Get()
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
    m[:3, 3] = joint.GetAttribute(f"physics:localPos{index}").Get()
    return m


class ArmKitchen(Kitchen):
    with_robot = True
    shoulder = "robot_fl_base_link"
    microphone = None
    food = None

    def __init__(self, app, *, parking, heading=math.pi, layout=None):
        self.layout = layout
        self.heading = heading
        self.origin = Rotation.from_rotvec([0, 0, heading]).as_matrix()
        self.parking = parking
        super().__init__(app, adaptive_tote=True)

    def prepare(self, stage):
        world = stage.GetPrimAtPath("/World")
        base = world.GetChild("robot_base").GetAttribute("xformOp:translate").Get()
        for prim in world.GetChildren():
            if not prim.GetName().startswith("robot_") or not prim.HasAPI(
                UsdPhysics.RigidBodyAPI
            ):
                continue
            pos, rot = (
                prim.GetAttribute("xformOp:" + k) for k in ("translate", "orient")
            )
            delta = self.origin @ np.array(pos.Get() - base)
            pos.Set(Gf.Vec3d(*(delta + self.parking).tolist()))
            rot.Set(
                Gf.Quatf(math.cos(self.heading / 2), 0, 0, math.sin(self.heading / 2))
                * rot.Get()
            )
        self.joints = []
        self.drives = []
        self.joint_frames = []
        for side in ("fl", "fr"):
            for i in range(1, 9):
                self._joint(world, f"{side}_joint{i}", i <= 6, 0.1 if i <= 6 else 0.005)
        self._joint(world, "lift", False, 0.01)
        self._base(stage, world)
        self.touch = set()
        if self.layout:
            from .food import Food

            self.food = Food(stage, self.layout)
        self.hits = {}
        self.actor_paths = {}
        for item in world.GetChildren():
            if item.HasAPI(UsdPhysics.RigidBodyAPI) and item.GetName().startswith(
                (
                    "robot_",
                    "knife",
                    "spatula",
                    "skillet",
                    "wok",
                    "freezer",
                    "board",
                    "tote_insert",
                    "bottle_",
                )
            ):
                PhysxSchema.PhysxContactReportAPI.Apply(item).CreateThresholdAttr(0.0)
        if not self.independent:
            PhysxSchema.PhysxContactReportAPI.Apply(
                world.GetChild("fridge")
            ).CreateThresholdAttr(0.0)
        self.subscription = self.sim.subscribe_contact_report_events(self._contacts)

    def _contacts(self, headers, data):
        for h in headers:
            if h.num_contact_data:
                paths = set()
                for actor in (h.actor0, h.actor1):
                    if actor not in self.actor_paths:
                        self.actor_paths[actor] = str(
                            PhysicsSchemaTools.intToSdfPath(actor)
                        )
                    paths.add(self.actor_paths[actor])
                if (
                    self.microphone is not None
                    or self.food is not None
                    or self.independent
                ):
                    pair = tuple(sorted(p.rsplit("/", 1)[-1] for p in paths))
                    if len(pair) == 2:
                        old, pos = self.hits.get(pair, (0.0, None))
                        for i in range(
                            h.contact_data_offset,
                            h.contact_data_offset + h.num_contact_data,
                        ):
                            contact = data[i]
                            # PhysX returns a fixed-size vector. Its Python
                            # iterator probes a fourth element and raises an
                            # expensive native bounds exception on every point.
                            u = contact.impulse
                            x, y, z = u[0], u[1], u[2]
                            impulse = math.sqrt(x * x + y * y + z * z)
                            if impulse > old or pos is None:
                                v = contact.position
                                pos = (v[0], v[1], v[2])
                            old += impulse
                        self.hits[pair] = (old, pos)
                if "/World/fridge" in paths:
                    self.touch.update(
                        p.split("/")[-1] for p in paths if p.startswith("/World/robot_")
                    )

    def _base(self, stage, world):
        # PhysX planar servo. Constrain roll, pitch and height. Keep collisions
        # active on the base instead of setting a kinematic transform per row.
        chassis = world.GetChild("robot_base")
        chassis.GetAttribute("physics:kinematicEnabled").Set(False)
        j = UsdPhysics.Joint.Define(stage, "/World/actuators/planar")
        j.CreateBody1Rel().SetTargets([chassis.GetPath()])
        j.CreateLocalPos0Attr(Gf.Vec3f(*self.parking))
        j.CreateLocalRot0Attr(
            Gf.Quatf(math.cos(self.heading / 2), 0, 0, math.sin(self.heading / 2))
        )
        j.CreateLocalRot1Attr(Gf.Quatf(2**-0.5, 0, 0, 2**-0.5))
        for axis in ("rotX", "rotY", "transZ"):
            limit = UsdPhysics.LimitAPI.Apply(j.GetPrim(), axis)
            limit.CreateLowAttr(1.0)
            limit.CreateHighAttr(-1.0)
        for axis, name, max_force, stiff, damp in [
            ("transX", "base_x", 310.0, 16000.0, 1850.0),
            ("transY", "base_y", 310.0, 16000.0, 1850.0),
            ("rotZ", "base_yaw", 100.0, 24.0, 2.5),
        ]:
            d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), axis)
            d.CreateStiffnessAttr(stiff)
            d.CreateDampingAttr(damp)
            d.CreateMaxForceAttr(max_force)
            self.drives.append(d.CreateTargetPositionAttr(0.0))
            self.joints.append(
                {
                    "name": name,
                    "limits": [-6.0, 6.0]
                    if axis != "rotZ"
                    else [-2 * math.pi, 2 * math.pi],
                    "home": 0.0,
                    "unit": "rad" if axis == "rotZ" else "m",
                    "increment": 0.05 if axis == "rotZ" else 0.018,
                }
            )
        self.previous_yaw = 0.0

    def _joint(self, world, name, angular, increment):
        j = world.GetChild("actuators").GetChild(name)
        drive = UsdPhysics.DriveAPI.Get(j, "angular" if angular else "linear")
        self.drives.append(drive.GetTargetPositionAttr())
        a, b = joint_frame(j, 0), joint_frame(j, 1)
        self.joint_frames.append((a, b))
        scale = math.pi / 180 if angular else 1.0
        self.joints.append(
            {
                "name": name,
                "unit": "rad" if angular else "m",
                "limits": [
                    scale * j.GetAttribute("physics:" + f + "Limit").Get()
                    for f in ("lower", "upper")
                ],
                "parent": a.tolist(),
                "child": b.tolist(),
                "home": self.drives[-1].Get() * scale,
                "increment": increment,
            }
        )

    def drive(self, actions):
        for joint, a, v in zip(self.joints, self.drives, actions, strict=True):
            a.Set(math.degrees(v) if joint["unit"] == "rad" else v)

    def base_pose(self):
        p, r = self.read("robot_base")
        return p, r @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    def state(self):
        base, r = self.base_pose()
        rel = self.origin.T @ r
        yaw = math.atan2(rel[1, 0], rel[0, 0])
        yaw += 2 * math.pi * round((self.previous_yaw - yaw) / (2 * math.pi))
        self.previous_yaw = yaw
        q = []
        poses = {}
        for start, side, name in [(0, "fl", "left"), (8, "fr", "right")]:
            parent = self.read(f"robot_{side}_base_link")
            tips = []
            for i, (a, b) in enumerate(self.joint_frames[start : start + 8], 1):
                p, u = parent
                v, w = self.read(f"robot_{side}_link{i}")
                axis = u @ a[:3, :3]
                if i <= 6:
                    rel = axis.T @ w @ b[:3, :3]
                    q.append(math.atan2(rel[1, 0], rel[0, 0]))
                    parent = v, w
                else:
                    q.append(float(axis[:, 2] @ (v + w @ b[:3, 3] - p - u @ a[:3, 3])))
                    tips.append(r.T @ (v - base))
            poses[name] = {
                "position": np.mean(tips, axis=0).tolist(),
                "quaternion_wxyz": np.roll(
                    Rotation.from_matrix(r.T @ parent[1]).as_quat(), 1
                ).tolist(),
            }
        lift = float(r[:, 2] @ (self.read("robot_lift")[0] - base))
        odom = [*map(float, ((self.origin.T @ (base - self.parking))[:2])), yaw]
        return {
            "joint_positions": q + [lift, *odom],
            "end_effectors": poses,
            "base_xy_yaw": odom,
            "lift_m": lift,
        }

    def rgb_frame(self, *, wait=False):
        # USD surface upload is only needed for an actual render. Contact,
        # heat, tissue deformation and failure still advance every tick.
        self.live.publish()
        if self.food is not None:
            for obj in self.food.pieces.values():
                obj.paint()
        return super().rgb_frame(wait=wait)

    def blade_driven(self):
        """An external actuator can load the blade before the first contact report."""
        return False

    def step(self, n, *, before_substep=None):
        if self.food is not None:
            # Keep the normal kitchen rate until the edge approaches a sample.
            # Thin sections need a shorter contact step to sustain a blade load.
            loaded = self.blade_driven() or any(
                "knife" in pair and any(obj.startswith("robot_") for obj in pair)
                for pair in self.hits
            )
            self.substeps = 4 if self.food.near_edge(self, loaded) else 2
        self.hits.clear()
        super().step(n, before_substep=before_substep)
        dt = n / 60
        if self.food is not None:
            self.food.advance(self, dt)
        if self.microphone is not None:
            p, r = self.base_pose()
            ear = p + r @ np.array([0.16, -0.042, 1.64])
            yaw = math.atan2(r[1, 0], r[0, 0])
            tap = self.live.tip if self.independent else self.read("faucet")[0]
            sources = {"tap": (tap, self.live.stats["flow_ml_s"] * 0.00025)}
            if self.independent:
                sources.update(self.live.sounds())
            for i, power in enumerate(
                [] if self.live.induction else self.live.stats["burners_W"]
            ):
                sources[str(i)] = (self.live.sites[i], power * 0.000003)
            if self.food is not None:
                for pan, rate in self.food.steam.items():
                    sources[pan] = (self.read(pan)[0], rate * 250)
            self.microphone.advance(dt, ear, yaw, self.hits, sources)

    def open_fixture(self, opening):
        # Only run during reset, before opening the workspace. Release the drive
        # and check the passive initial state before accepting any robot action.
        self.live.set("fridge", opening / 101)
        for _ in range(45):
            self.step(3)
        self.live.free_door("fridge")
        self.settle_tote()
        for _ in range(30):
            self.step(3)
        self.touch.clear()
