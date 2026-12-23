"""Isolated, robot-free baseline room tests. Caller owns the guarded Kit process."""

import json
import math
from pathlib import Path

import carb
import cv2
import numpy as np
import omni.physx
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, PhysicsSchemaTools, UsdGeom, UsdPhysics, UsdUtils
from scipy.spatial.transform import Rotation


def pose(prim):
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    return np.array(m.ExtractTranslation()), np.array(m.ExtractRotationMatrix()).T


class Utilities:
    """Low-order heat and plumbing for baseline rooms with independently authored assets."""

    def __init__(self, stage, contract):
        self.stage = stage
        self.cfg = contract
        self.kg = [
            (
                float(
                    stage.GetPrimAtPath(b["vessel"]).GetAttribute("physics:mass").Get()
                    or 1.0
                )
                if b.get("vessel")
                else 0.0
            )
            for b in contract["burners"]
        ]
        self.temp = [22.0] * len(self.kg)
        self.air = []
        self.reservoir = 0.0
        self.supplied = 0.0
        self.drained = 0.0
        self.fire = [0.0] * len(self.kg)
        self.flow = 0.0
        self.t = 0.0
        self.input_J = 0.0
        self.transferred_J = 0.0

    def set(self, level, flow):
        if not 0 <= level <= 1 or not 0 <= flow <= 1:
            raise ValueError("Expected unit control fractions")
        self.flow = flow
        for item, value in [(self.cfg["water"], flow)] + [
            (v, level) for v in self.cfg["burners"]
        ]:
            prim = self.stage.GetPrimAtPath(item["visual"])
            if not prim:
                raise ValueError(item["visual"])
            UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(
                "inherited" if value else "invisible"
            )
        self.fire = [level] * len(self.fire)

    def advance(self, dt):
        self.t += dt
        water = self.cfg["water"]
        if self.flow:
            fall = water["tip"][2] - water["floor_z"]
            if fall <= 0:
                raise ValueError("Bad spout height")
            incoming = self.flow * water["rate_ml_s"] * dt
            self.supplied += incoming
            self.air.append((self.t + math.sqrt(2 * fall / 9.81), incoming))
        while self.air and self.air[0][0] <= self.t:
            self.reservoir += self.air.pop(0)[1]
        drained = min(self.reservoir, dt * 55 * math.sqrt(self.reservoir / 90))
        self.reservoir -= drained
        self.drained += drained
        for i, b in enumerate(self.cfg["burners"]):
            energy = self.fire[i] * b["watts"] * dt
            self.input_J += energy
            if not self.kg[i]:
                continue
            v = self.stage.GetPrimAtPath(b["vessel"])
            pos, _ = pose(v)
            r = pos - b["center"]
            contact = abs(r[2]) < 0.17 and np.linalg.norm(r[:2]) < 0.11
            q = 0.48 * energy if contact else 0.0
            self.transferred_J += q
            self.temp[i] += (q - 3.0 * dt * (self.temp[i] - 22)) / (self.kg[i] * 510)

    def report(self):
        return dict(
            temperature_C=list(self.temp),
            input_J=self.input_J,
            absorbed_J=self.transferred_J,
            supplied_ml=self.supplied,
            retained_ml=self.reservoir,
            drained_ml=self.drained,
            error_ml=self.supplied
            - self.reservoir
            - self.drained
            - sum(v for _, v in self.air),
        )


def verify(app, folder, out):
    folder = Path(folder)
    spec = json.loads((folder / "interaction.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    if (out / "checks.json").exists():
        raise FileExistsError(out)
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(folder / "scene.usda")):
        raise ValueError(folder)
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
        scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
        scene.CreateGravityMagnitudeAttr(9.81)
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    sim = omni.physx.get_physx_simulation_interface()
    eng = omni.physx.get_physx_interface()
    cfg = carb.settings.get_settings()
    for key, v in [
        ("post/aa/op", 3),
        ("post/dlss/execMode", 2),
        ("indirectDiffuse/enabled", True),
        ("ambientOcclusion/enabled", True),
    ]:
        cfg.set("/rtx/" + key, v)
    drives = {}
    for item in spec["joints"]:
        path = item["joint"]
        node = stage.GetPrimAtPath(path)
        linear = node.IsA(UsdPhysics.PrismaticJoint)
        if not linear and not node.IsA(UsdPhysics.RevoluteJoint):
            raise ValueError(path)
        rel = node.GetRelationship("physics:body1").GetTargets()
        member = stage.GetPrimAtPath(rel[0])
        d = UsdPhysics.DriveAPI.Apply(node, "linear" if linear else "angular")
        d.CreateTargetPositionAttr(0.0)
        d.CreateTargetVelocityAttr(0.0)
        d.CreateMaxForceAttr(float(item["force"]))
        d.CreateDampingAttr(34.0 if linear else 4.0)
        d.CreateStiffnessAttr(460.0 if linear else 24.0)
        drives[path] = (member, linear, d, pose(member), float(item["target"]))
    util = Utilities(stage, spec)
    loose = {}
    for path in spec["loose"]:
        p = stage.GetPrimAtPath(path)
        rb = UsdPhysics.RigidBodyAPI(p)
        if (
            not rb
            or rb.GetKinematicEnabledAttr().Get()
            or not rb.GetRigidBodyEnabledAttr().Get()
        ):
            raise ValueError("Not dynamic " + path)
        loose[path] = pose(p)[0]
    for _ in range(6):
        app.update()
    sid = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    sim.attach_stage(sid)
    t = 0.0

    def step(n, load=None):
        nonlocal t
        for i in range(n):
            if load:
                key, force = load
                p = eng.get_rigidbody_transformation(key)["position"]
                sim.apply_force_at_pos(
                    sid,
                    PhysicsSchemaTools.sdfPathToInt(key),
                    carb.Float3(0, 0, force),
                    carb.Float3(*p),
                    "Force",
                )
            sim.simulate(1 / 120, t)
            sim.fetch_results()
            t += 1 / 120
            if (i + 1) % 6 == 0:
                eng.update_transformations(False, True, True)
                util.advance(0.05)
        eng.update_transformations(False, True, True)

    cam = UsdGeom.Camera.Define(stage, "/ReviewProbe")
    transform = cam.AddTransformOp()
    rp = rep.create.render_product(cam.GetPath().pathString, (1280, 720))
    ann = rep.AnnotatorRegistry.get_annotator("rgb")
    ann.attach(rp)

    def view(name, tag="", samples=9):
        lens = UsdGeom.Camera.Get(stage, "/World/" + name)
        if not lens:
            raise ValueError(name)
        transform.Set(lens.ComputeLocalToWorldTransform(0))
        ratio = (
            lens.GetHorizontalApertureAttr().Get()
            / lens.GetVerticalApertureAttr().Get()
        )
        h = lens.GetHorizontalApertureAttr().Get() * max(1, 16 / 9 / ratio)
        cam.CreateFocalLengthAttr(lens.GetFocalLengthAttr().Get())
        cam.CreateHorizontalApertureAttr(h)
        cam.CreateVerticalApertureAttr(h * 9 / 16)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.008, 80.0))
        for _ in range(samples):
            rep.orchestrator.step(
                rt_subframes=1,
                delta_time=0.0,
                pause_timeline=True,
                wait_for_render=True,
            )
        im = ann.get_data().copy()
        a = max(0, int((720 - 1280 / ratio) / 2))
        b = max(0, int((1280 - 720 * ratio) / 2))
        image = im[a : 720 - a, b : 1280 - b, :3]
        if image.std() < 3 or not cv2.imwrite(
            str(out / f"{name}{tag}.png"), image[:, :, ::-1]
        ):
            raise ValueError("RGB readback")

    def distance(record):
        p, linear, _, (x, r), _ = record
        y, q = pose(p)
        return float(
            np.linalg.norm(y - x)
            if linear
            else np.degrees(Rotation.from_matrix(q @ r.T).magnitude())
        )

    try:
        step(180)
        initial = util.report()
        drift = {
            p: float(np.linalg.norm(pose(stage.GetPrimAtPath(p))[0] - x))
            for p, x in loose.items()
        }
        for name in ("Review", "Detail", "Reverse"):
            view(name)
        util.set(0.86, 1.0)
        step(216)
        active = util.report()
        view("Review", "_active")
        view("Detail", "_active")
        util.set(0.0, 0.0)
        for p, (_, _, d, _, v) in drives.items():
            d.GetTargetPositionAttr().Set(v)
        (out / "motion").mkdir()
        for index in range(42):
            step(6)
            view("Review", f"_motion_{index:03}", 4 if index == 0 else 2)
            (out / f"Review_motion_{index:03}.png").replace(
                out / "motion" / f"{index:03}.png"
            )
        opening = {p: distance(v) for p, v in drives.items()}
        view("Review", "_open")
        for _, _, d, _, _ in drives.values():
            d.GetTargetPositionAttr().Set(0.0)
        step(270)
        motion = {
            p: dict(
                opened=opening[p],
                closed=distance(v),
                target=v[-1],
                unit="m" if v[1] else "deg",
            )
            for p, v in drives.items()
        }
        for m in motion.values():
            m["pass"] = m["opened"] > 0.65 * abs(m["target"]) and m[
                "closed"
            ] < 0.12 * abs(m["target"])
        key = next(iter(loose))
        part = stage.GetPrimAtPath(key)
        start = pose(part)[0]
        force = 16.0 * float(part.GetAttribute("physics:mass").Get())
        sim.wake_up(sid, PhysicsSchemaTools.sdfPathToInt(key))
        step(18, (key, force))
        height = float(pose(part)[0][2] - start[2])
        step(150)
        rest = float(pose(part)[0][2] - start[2])
        final = util.report()
        heat_probe = None
        if not any(util.kg):
            # An empty range must supply no energy to a nonexistent pan.
            # After all reference images, place a session-only 1 kg test
            # disc on one grate and run a separate loaded positive control.
            x, y, z = spec["burners"][0]["center"]
            path = "/World/ThermalProbe"
            if stage.GetPrimAtPath(path):
                raise ValueError("Reserved probe path is in use")
            disc = UsdGeom.Cylinder.Define(stage, path)
            disc.CreateRadiusAttr(0.105)
            disc.CreateHeightAttr(0.014)
            disc.CreateAxisAttr("Z")
            disc.AddTranslateOp().Set(Gf.Vec3d(x, y, z + 0.034))
            prim = disc.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(1.0)
            UsdPhysics.CollisionAPI.Apply(prim)
            step(120)
            pos, _ = pose(prim)
            spec["burners"][0]["vessel"] = path
            util.kg[0] = 1.0
            util.set(0.65, 0.0)
            step(180)
            heat_probe = dict(
                on=util.report(), settled_m=pos.tolist(), center_m=[x, y, z]
            )
            util.set(0.0, 0.0)
            step(60)
            heat_probe["off"] = util.report()
        checks = dict(
            motion=bool(drives) and all(m["pass"] for m in motion.values()),
            settled=bool(loose) and max(drift.values()) < 0.05,
            lift=height > 0.025,
            land=abs(rest) < 0.04,
            water=active["retained_ml"] > 0 and abs(final["error_ml"]) < 0.001,
            drain=final["retained_ml"] < active["retained_ml"] * 0.1,
            heat=active["input_J"] > 0
            and initial["input_J"] == 0
            and active["input_J"] == final["input_J"],
            transfer=(
                active["absorbed_J"] == 0
                and abs(heat_probe["settled_m"][2] - z - 0.007) < 0.012
                and heat_probe["on"]["temperature_C"][0] > 22.0
                and heat_probe["on"]["absorbed_J"]
                == heat_probe["off"]["absorbed_J"]
                > 0
            )
            if heat_probe
            else (
                active["absorbed_J"] > 0
                and all(
                    not mass or temp > 22.0
                    for mass, temp in zip(util.kg, active["temperature_C"])
                )
            ),
        )
        stats = dict(
            checks=checks,
            initial=initial,
            on=active,
            off=final,
            heat_probe=heat_probe,
            motion=motion,
            drift_m=drift,
            lifted=key,
            force_N=force,
            rise_m=height,
            land_m=rest,
        )
        (out / "checks.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        print(
            "ROOM",
            folder.name,
            checks,
            [p for p, m in motion.items() if not m["pass"]],
            flush=True,
        )
        return all(checks.values())
    finally:
        ann.detach(rp)
        rp.destroy()
        sim.detach_stage()
        ctx.close_stage()
        for _ in range(5):
            app.update()
