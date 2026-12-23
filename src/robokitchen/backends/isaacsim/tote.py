"""Reproducible loading of the live kitchen tote. Imported only inside Kit."""

import json

import carb
import numpy as np
from pxr import Gf, Vt, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics

from robokitchen.data import REVISION
from robokitchen.evaluation.tote import CASES, GROUPS, PARTS, AXES, HZ
from robokitchen.video.tote import Capture
from .live import Kitchen, dt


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
        rotation = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), 32.42).GetQuat())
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


def clips(stage, rest, tags, names):
    """Attach free, force-driven test masses to the tagged ends of the straps."""
    origin = stage.GetPrimAtPath("/World/tote").GetAttribute("xformOp:translate").Get()
    for tag, name in zip((-2, 2), names):
        ids = np.flatnonzero(tags == tag)
        if not len(ids):
            raise ValueError("Handle patch missing")
        center = rest[ids].mean(0)
        clip = UsdGeom.Sphere.Define(stage, "/World/" + name)
        clip.AddTranslateOp().Set(origin + Gf.Vec3d(*map(float, center)))
        clip.CreateRadiusAttr(0.014)
        clip.CreateDisplayColorAttr([(0.98, 0.32, 0.065)])
        prim = clip.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(0.055)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.000012))
        rig = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rig.CreateMaxLinearVelocityAttr(0.60)
        rig.CreateAngularDampingAttr(4.0)
        link = stage.DefinePrim("/World/pinch_" + name, "OmniPhysicsVtxXformAttachment")
        link.GetRelationship("omniphysics:src0").SetTargets(["/World/tote/sim_mesh"])
        link.GetRelationship("omniphysics:src1").SetTargets([prim.GetPath()])
        link.GetAttribute("omniphysics:vtxIndicesSrc0").Set(ids.tolist())
        link.GetAttribute("omniphysics:localPositionsSrc1").Set(
            Vt.Vec3fArray.FromNumpy((rest[ids] - center).astype("f"))
        )


class Rig(Kitchen):
    def __init__(self, app, case, profile):
        self.tote_profile = profile
        self.case = case
        super().__init__(app)

    def prepare(self, stage):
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
        self.grips = ["grip_front", "grip_back"][
            : {"single": 1, "pair": 2}.get(self.case.kind, 0)
        ]
        if self.grips:
            clips(stage, self.rest, self.tags, self.grips)
        if self.case.kind in ("squeeze", "press"):
            pads(stage, self.case.kind == "press")
        if self.case.kind == "unstitched":
            stage.GetPrimAtPath("/World/insert_stitches").SetActive(False)
        if self.case.empty:
            for name in PARTS:
                stage.GetPrimAtPath("/World/" + name).SetActive(False)

    def force_at(self, name, F):
        self.sim.apply_force_at_pos(
            self.sid,
            PhysicsSchemaTools.sdfPathToInt("/World/" + name),
            carb.Float3(*F.tolist()),
            carb.Float3(*self.read(name)[0].tolist()),
            "Force",
        )

    def drive(self, i):
        """Apply one 60 Hz sample. Signed pad effort is per side."""
        case = self.case
        elapsed = i - case.start
        if case.kind == "drag":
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
        elif 0 <= elapsed < case.duration:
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
    k.camera("table")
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
        if case.kind == "drag" and case.start <= i < case.start + case.duration:
            if not k.grab:
                raise RuntimeError("Drag lost the grab")
            load = k.drag_force.copy()
        loads.append(load)
    np.savez_compressed(
        out / "motion.npz",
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


def run(app, out, names, repeats, profile="live"):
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
