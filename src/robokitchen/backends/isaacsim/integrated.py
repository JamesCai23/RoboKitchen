"""Private force fixture for testing the live robot kitchen without a policy."""

import json
from time import perf_counter

import carb
import numpy as np
from pxr import Gf
from pxr import PhysicsSchemaTools as T
from pxr import PhysxSchema as X
from pxr import UsdPhysics as P

from robokitchen.harness.workspace import catalog
from robokitchen.renderers.audio.microphone import Microphone
from robokitchen.tasks import load_evaluator

from .arm import ArmKitchen
from .native import set_pose
from .robot_camera import RobotCamera


class Probe(ArmKitchen):
    load_N = 0.0

    def prepare(self, stage):
        super().prepare(stage)
        start = [-0.002, -0.0435, 0.997]
        set_pose(stage, "knife", start, np.eye(3))
        blade = stage.GetPrimAtPath("/World/knife")
        rb = X.PhysxRigidBodyAPI.Apply(blade)
        rb.CreateDisableGravityAttr(True)
        rb.CreateLinearDampingAttr(15.0)
        guide = P.Joint.Define(stage, "/World/test_guide")
        guide.CreateBody1Rel().SetTargets([blade.GetPath()])
        guide.CreateLocalPos0Attr(Gf.Vec3f(*start))
        lim = P.LimitAPI.Apply(guide.GetPrim(), "transZ")
        lim.CreateLowAttr(-0.02)
        lim.CreateHighAttr(0.01)
        for axis in ("rotX", "rotY", "rotZ", "transX", "transY"):
            lim = P.LimitAPI.Apply(guide.GetPrim(), axis)
            lim.CreateLowAttr(1.0)
            lim.CreateHighAttr(-1.0)

    def blade_driven(self):
        return bool(self.load_N)

    def apply_loads(self):
        if self.load_N:
            self.sim.apply_force_at_pos(
                self.sid,
                T.sdfPathToInt("/World/knife"),
                carb.Float3(0.0, 0.0, -self.load_N),
                carb.Float3(-0.002, 0.13, 0.985),
                "Force",
            )


class InspectionCamera(RobotCamera):
    """Inspect the same sensor pipeline from two private review views."""

    view = "stove"

    def mount(self):
        k = self.env
        name = "skillet" if self.view == "stove" else "board"
        offset = np.array(
            [0.16, -0.10, 0.34] if name == "skillet" else [0.14, -0.04, 0.17]
        )
        target = k.read(name)[0] + np.array(
            [0.0, -0.07, 0.04] if name == "board" else [0.0, 0.0, 0.01]
        )
        k.eye = target + offset
        k.yaw = float(np.arctan2(-offset[0], -offset[1]))
        k.pitch = float(np.arctan2(-offset[2], np.linalg.norm(offset[:2])))
        k.fov = 82


def run(app, out):
    spec = catalog()["split_zucchini"]
    evaluator = load_evaluator("split_zucchini")
    k = Probe(
        app, parking=spec["parking_m"], heading=spec["heading_rad"], layout=spec["food"]
    )
    warmup = perf_counter()
    k.settle_tote()
    warmup_wall = perf_counter() - warmup
    warmup_sim = k.t
    k.microphone = Microphone()
    camera = InspectionCamera(k, True)
    try:
        (out / "frames").mkdir()
        for name in k.live.dials:
            k.live.set(name, 0.82)
        for pan in k.live.pans.values():
            pan.T[:] = 125.0
        rows = [evaluator.measure(k)]
        start = perf_counter()
        for i in range(88):
            before = perf_counter()
            k.load_N = 12.0 if 15 <= i < 38 and not k.food.events else 0.0
            k.step(3)
            rows.append(
                dict(
                    tick=i + 1,
                    load_N=k.load_N,
                    substeps=k.substeps,
                    **evaluator.measure(k),
                    step_ms=(perf_counter() - before) * 1000,
                    tote_asleep=k.idle_tote.sleeping,
                )
            )
        wall = perf_counter() - start
        views = {}
        for j, name in enumerate(("stove", "prep")):
            camera.view = name
            views[name] = camera.capture(out, j, 4.4)
        final = rows[-1]["food"]
        result = evaluator.score(spec, rows)
        tests = {
            "unloaded": not any(r["food"]["splits"] for r in rows[:16]),
            "loaded": len(final["splits"]) == 1
            and final["splits"][0]["work_J"] > 0
            and final["splits"][0]["inventory_error"] < 1e-8,
            "withdrawn_and_supported": result["success"],
            "deformed": final["deformation_mm"] > 0,
            "heat_transfer": final["pan_J"]["skillet"] > 0
            and final["contact_m2"]["skillet"] > 0,
            "two_foods": all(
                final["pieces"][name]["mean_C"]
                > rows[0]["food"]["pieces"][name]["mean_C"] + 1
                for name in ("pan_zucchini", "pan_mushroom")
            ),
            "microphone": views["stove"]["audio"]["available"],
            "thermal": views["stove"]["thermal"]["valid_pixels"] > 0,
        }
        evidence = {
            "mode": "guided_fixture",
            "preheat_C": 125,
            "settle_sim_s": warmup_sim,
            "settle_wall_s": warmup_wall,
            "sim_s": 4.4,
            "wall_s": wall,
            "rtf": 4.4 / wall,
            "checks": tests,
            "views": views,
            "rows": rows,
        }
        (out / "integrated.json").write_text(
            json.dumps(evidence, indent=2, allow_nan=False)
        )
        if not all(tests.values()):
            raise RuntimeError(f"Live kitchen check failed {tests}")
    finally:
        camera.close()
        k.subscription = None
