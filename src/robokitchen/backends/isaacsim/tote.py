"""Reproducible loading of the live kitchen tote. Imported only inside Kit."""

import json

import carb
import numpy as np
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics

from robokitchen.data import REVISION
from robokitchen.evaluation.tote import CASES, GROUPS, PARTS, HZ
from robokitchen.video.tote import Capture
from .live import Kitchen, dt
from robokitchen.scenes.kitchen.tote import AXES, ANGLE, GRIPS, clips


def pads(stage, top):
    """Opposed dynamic plates on low-friction prismatic guides."""
    for side, name in [(1, "top")] if top else [(-1, "front"), (1, "back")]:
        xyz = (
            Gf.Vec3d(0.95, -2.32, 1.222)
            if top
            else Gf.Vec3d(
                *(
                    [0.95, -2.32, 0.751]
                    + AXES[:, 1] * (side * 0.206)
                    + np.array([0, 0, 0.151])
                )
            )
        )
        rotation = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), ANGLE).GetQuat())
        body = UsdGeom.Cube.Define(stage, "/World/pad_" + name)
        body.CreateSizeAttr(1.0)
        body.AddTranslateOp().Set(xyz)
        body.AddOrientOp().Set(rotation)
        body.AddScaleOp().Set((0.29, 0.32, 0.018) if top else (0.242, 0.016, 0.164))
        body.CreateDisplayColorAttr([(0.14, 0.35, 0.47)])
        prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.45)
        UsdPhysics.CollisionAPI.Apply(prim)
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(0.003)
        rig = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rig.CreateDisableGravityAttr(True)
        rig.CreateLinearDampingAttr(18.0)
        rig.CreateMaxLinearVelocityAttr(0.28)
        joint = UsdPhysics.PrismaticJoint.Define(stage, "/World/guide_" + name)
        joint.CreateBody1Rel().SetTargets([prim.GetPath()])
        joint.CreateAxisAttr("Z" if top else "Y")
        joint.CreateLocalPos0Attr(Gf.Vec3f(xyz))
        joint.CreateLocalRot0Attr(rotation)
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateLowerLimitAttr(-0.295 if top else (-0.145 if side > 0 else 0.0))
        joint.CreateUpperLimitAttr(0.145 if side < 0 else 0.0)


class Rig(Kitchen):
    def __init__(self, app, case, profile):
        self.tote_profile = profile
        self.case = case
        super().__init__(app)

    def prepare(self, stage):
        self.external = []
        self.goal = None
        self.hand_trace = []
        self.halfloads = []
        self.mesh = UsdGeom.Mesh(self.tote)
        self.rest = np.array(self.mesh.GetPointsAttr().Get())
        self.faces = np.array(self.mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        self.tags = np.array(self.tote.GetCustomDataByKey("toteRegions"))
        self.offsets = []
        self.masses = []
        cache = UsdGeom.BBoxCache(0, ["default", "render", "proxy"])
        for name in PARTS:
            p = stage.GetPrimAtPath("/World/" + name)
            self.offsets.append(
                tuple(
                    cache.ComputeUntransformedBound(p)
                    .ComputeAlignedRange()
                    .GetMidpoint()
                )
            )
            self.masses.append(p.GetAttribute("physics:mass").Get())
        self.offsets = np.array(self.offsets)
        self.grips = GRIPS[
            : {"single": 1, "pair": 2, "transport": 2, "grasp": 2}.get(
                self.case.kind, 0
            )
        ]
        if self.grips:
            if self.tote_profile == "webbing":
                for name in self.grips:
                    UsdGeom.Sphere(stage.GetPrimAtPath("/World/" + name)).MakeVisible()
            else:
                clips(stage, self.rest, self.tags, self.grips)
        if self.case.kind in ("squeeze", "press"):
            pads(stage, self.case.kind == "press")
        if self.case.kind == "unstitched":
            stage.GetPrimAtPath("/World/insert_stitches").SetActive(False)
            if self.tote_profile == "webbing":
                for name in GRIPS:
                    for i in (0, 1):
                        stage.GetPrimAtPath(f"/World/tension_{name}_{i}").SetActive(
                            False
                        )
        if self.case.empty:
            for name in PARTS:
                stage.GetPrimAtPath("/World/" + name).SetActive(False)

    def force_at(self, name, F):
        self.external.append((name, F))

    def apply_loads(self):
        for name, F in self.external:
            self.exert(name, F)
        if self.goal is not None:
            efforts = self.move_grips(self.goal, self.case.newtons)
            self.halfloads.append(efforts)
            self.hand_trace.append(efforts)
        elif self.case.kind == "grasp" and self.grab:
            self.halfloads.append(self.handle_forces)
            self.hand_trace.append(self.handle_forces)
        elif self.case.kind in ("transport", "grasp"):
            self.hand_trace.append(np.zeros((2, 3)))

    def exert(self, name, F):
        self.sim.apply_force_at_pos(
            self.sid,
            PhysicsSchemaTools.sdfPathToInt("/World/" + name),
            carb.Float3(*F.tolist()),
            carb.Float3(*self.read(name)[0].tolist()),
            "Force",
        )

    def drive(self, i):
        """Apply one 60 Hz sample. Signed pad effort is per side."""
        self.external.clear()
        self.goal = None
        self.halfloads.clear()
        case = self.case
        elapsed = i - case.start
        if case.kind == "grasp" and elapsed == 0:
            self.command(["power", case.newtons])
            # Use the same camera, ray test, input messages and load cap as the viewer.
            right, up, forward = self.basis()
            scale = np.tan(np.deg2rad(self.fov / 2))
            x, _ = self.capture()
            for v in x[self.tags == -2] - self.eye:
                u0 = 0.5 + 0.5 * (v @ right) / (scale * (v @ forward))
                v0 = 0.5 - 0.5 * (v @ up) / (scale * (v @ forward)) * (16 / 9)
                self.command(["pick", u0, v0])
                if self.grab and self.holding_straps:
                    self.start_xy = (u0, v0)
                    break
            else:
                raise RuntimeError("Could not pick a visible handle")
        if case.kind == "grasp" and 0 <= elapsed < case.duration:
            phase = min(1.0, (elapsed + 1) / 90, (case.duration - elapsed) / 90)
            self.command(["drag", self.start_xy[0], self.start_xy[1] - 0.32 * phase])
        elif case.kind == "grasp" and elapsed == case.duration:
            self.command(["release"])
        if case.kind == "transport" and 0 <= elapsed < case.duration:
            if not elapsed:
                self.hand_last = self.hand_points()
                self.starting = self.hand_last[:2].copy()
            t = (elapsed + 1) / HZ

            def smooth(x):
                return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))

            dz = 0.70 * (smooth(t / 2) - smooth((t - 3) / 2))
            self.goal = (
                self.starting
                + np.array([0.0, 0.0, dz])
                + AXES[:, 0] * (0.105 * smooth(t - 2))
            )
        elif case.kind == "drag":
            if elapsed == 0:
                self.command(["power", case.newtons])
                self.command(["pick", 0.45, 0.55])
                if self.selected != "tote_insert":
                    raise RuntimeError(f"Table ray missed tote: {self.selected}")
            if 0 <= elapsed < case.duration:
                f = min(1.0, (elapsed + 1) / case.ramp)
                self.command(["drag", 0.45 + case.dx * f, 0.55 + case.dy * f])
            elif elapsed == case.duration:
                self.command(["release"])
        elif case.kind != "grasp" and 0 <= elapsed < case.duration:
            if case.kind == "press":
                load = case.newtons if elapsed < case.duration - 36 else -5.0
                force = np.array([0.0, 0.0, -load])
                self.force_at("pad_top", force)
                return force
            if case.kind == "squeeze":
                # Final 0.6 s retracts both jaws before free recovery.
                load = case.newtons if elapsed < case.duration - 36 else -5.0
                for sign, name in ((1, "pad_front"), (-1, "pad_back")):
                    self.force_at(name, sign * load * AXES[:, 1])
                return load * AXES[:, 1]
            F = np.array(case.axis) * case.newtons
            if self.grips:
                for grip in self.grips:
                    self.force_at(grip, F / len(self.grips))
            else:
                self.force_at("tote_insert", F)
            return F
        return np.zeros(3)

    def capture(self):
        tr = np.array(self.mesh.ComputeLocalToWorldTransform(0))
        cloth = np.asarray(self.mesh.GetPointsAttr().Get()) @ tr[:3, :3] + tr[3, :3]
        bodies = ["tote_insert"] + ([] if self.case.empty else list(PARTS))
        bodies += self.grips
        if self.case.kind == "squeeze":
            bodies += ["pad_front", "pad_back"]
        if self.case.kind == "press":
            bodies += ["pad_top"]
        return cloth, np.stack(
            [np.column_stack((r, p)) for p, r in map(self.read, bodies)]
        )


def trial(k, out):
    case = k.case
    k.hand_trace.clear()  # Exclude the twelve unforced startup ticks.
    k.camera("table")
    if case.kind in ("transport", "single", "pair"):
        k.pitch += 0.145
        k.fov = 81.0

    out.mkdir(parents=True, exist_ok=True)
    video = Capture(k, out)
    cloth, poses, loads = [], [], []
    for i in range(case.steps + 1):
        if i % 2 == 0:
            x, t = k.capture()
            cloth.append(x.astype("f"))
            poses.append(t.astype("f"))
        if i % case.stride == 0:
            video.record(i)
        if i == case.steps:
            break
        load = k.drive(i)
        k.step(1)
        if (
            case.kind in ("drag", "grasp")
            and case.start <= i < case.start + case.duration
        ):
            if not k.grab:
                raise RuntimeError("Drag lost the grab")
            load = k.drag_force.copy()
        if k.halfloads:
            load = np.mean(k.halfloads, axis=0).sum(axis=0)
        loads.append(load)
    np.savez_compressed(
        out / "motion.npz",
        hand_trace=np.asarray(k.hand_trace),
        cloth=cloth,
        poses=poses,
        forces=loads,
        rest=k.rest,
        tags=k.tags,
        faces=k.faces,
        masses=k.masses,
        offsets=k.offsets,
    )
    print("TOTE_CAPTURE", out.name, len(poses), flush=True)


def run(app, out, names, repeats, profile="webbing"):
    if dt != 1 / HZ:
        raise RuntimeError("Tote benchmark clock differs from viewer")
    from dataclasses import asdict

    plan = {f"{n}-{i + 1:02}": asdict(CASES[n]) for i in range(repeats) for n in names}
    (out / "tote.json").write_text(
        json.dumps(
            dict(
                schema=1,
                profile=profile,
                hz=HZ,
                revision=REVISION,
                groups=GROUPS,
                trials=plan,
            ),
            indent=2,
        )
        + "\n"
    )
    k = None
    for key in plan:
        name = key.rsplit("-", 1)[0]
        print("TOTE_START", key, flush=True)
        if k is None:
            k = Rig(app, CASES[name], profile)
        else:
            k.case = CASES[name]
            k.mesh = None
            k.reset()
        trial(k, out / key)
