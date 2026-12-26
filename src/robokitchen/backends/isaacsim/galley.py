"""Bind the physical devices in a room manifest to an ALOHA session."""

import json
import math
from types import SimpleNamespace

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, Vt
from pxr import UsdPhysics as P
from scipy.spatial.transform import Rotation

from robokitchen.behaviors.appliances.galley import Galley
from robokitchen.data import asset_path

from .arm import ArmKitchen
from .live import Kitchen
from .portions import PortionSet
from .room import pose


def read_json(path):
    return json.loads(path.read_bytes())


class Station(ArmKitchen):
    """Compose the robot in an anonymous session. No K01 room layer is loaded."""

    independent = True

    def __init__(self, app, spec):
        self.configure(spec)
        Kitchen.__init__(self, app)

    def configure(self, spec):
        self.spec = spec
        self.asset = asset_path(spec["scene"])
        self.parking = spec["parking_m"]
        self.heading = spec["heading_rad"]
        self.origin = Rotation.from_rotvec([0, 0, self.heading]).as_matrix()
        self.layout = None
        self.microphone = None
        self.food = None

    def prepare(self, stage):
        layer = stage.GetSessionLayer()
        layer.subLayerPaths.append(str(asset_path("robots/aloha_tracer2/mobile.usdc")))
        if not any(p.IsA(P.Scene) for p in stage.Traverse()):
            ps = P.Scene.Define(stage, "/World/Physics")
            ps.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
            ps.CreateGravityMagnitudeAttr(9.81)
        super().prepare(stage)
        self.live = RoomDevices(self, stage)

    def initialize(self):
        # Establish initial conditions before the public clock, then disconnect
        # the private actuators. The policy must move the actual joints.
        for name, target in self.spec.get("initial", {}).items():
            self.live.command(name, target)
        for _ in range(35):
            self.step(3)
        self.live.release()
        for _ in range(4):
            self.step(3)
        self.live.baseline()


class RoomDevices:
    def __init__(self, k, stage):
        self.k = k
        self.stage = stage
        root = k.asset.parent
        self.fn = fn = read_json(root / "function.json")
        self.plan = plan = read_json(root / "interaction.json")
        self.dials = fn["dials"]
        self.induction = fn["kind"] == "induction"
        self.tip = np.array(plan["water"]["tip"])
        self.sites = [np.array(b["center"]) for b in plan["burners"]]
        self.joints = {}
        self.balanced = {fn["oven"], fn.get("washer")}
        self.focus = set(
            fn["dials"] + [fn["tap"]] + fn.get("cold", []) + fn.get("freezer", [])
        )
        self.focus.update(
            fn[t]
            for t in ["oven", "oven_dial", "washer", "washer_dial", "hood"]
            if t in fn
        )
        if "second_tap" in fn:
            self.focus.add(fn["second_tap"]["id"])
        self.focus.update(k.spec.get("watch", []))
        for j in plan["joints"]:
            prim = stage.GetPrimAtPath(j["joint"])
            base = stage.GetPrimAtPath(
                prim.GetRelationship("physics:body1").GetTargets()[0]
            )
            name = base.GetName()
            lin = prim.IsA(P.PrismaticJoint)
            drive = P.DriveAPI.Apply(prim, "linear" if lin else "angular")
            drive.CreateMaxForceAttr(float(j["force"]))
            drive.CreateTargetVelocityAttr(0.0)
            drive.CreateTargetPositionAttr(0.0)
            drive.CreateStiffnessAttr(1.8 if name in self.balanced else 0.0)
            drive.CreateDampingAttr(
                2.0 if name in self.balanced else (12.0 if lin else 0.04)
            )
            self.joints[name] = (drive, pose(base), lin, float(j["target"]))
            if name in self.focus:
                PhysxSchema.PhysxContactReportAPI.Apply(base).CreateThresholdAttr(0.0)
        if not self.focus <= self.joints.keys():
            raise ValueError(self.focus - self.joints.keys())
        self.vessels = fn["vessels"]
        self.pans = {}
        self.held = set()
        self.piece = None
        self.obj = k.spec.get("portion")
        self.goal = k.spec.get("goal", {})
        if self.goal.get("pan") and self.goal["pan"] in self.vessels:
            lid = self.vessels[self.goal["pan"]].get("lid")
            if lid and lid.lower() in fn["stations"]:
                self.prim(lid).GetAttribute("xformOp:translate").Set(
                    Gf.Vec3d(*fn["stations"][lid.lower()])
                )
        masses = {}
        for name, v in self.vessels.items():
            obj = self.prim(name)
            masses[name] = float(obj.GetAttribute("physics:mass").Get())
            PhysxSchema.PhysxContactReportAPI.Apply(obj).CreateThresholdAttr(0.0)
            r = v["radius_m"]
            points = [
                [r * i / 5, r * j / 5, v["floor_m"]]
                for i in range(-5, 6)
                for j in range(-5, 6)
                if i * i + j * j <= 25
            ]
            self.pans[name] = SimpleNamespace(
                xyz=np.asarray(points), T=np.full(len(points), 22.0), h=0.026, spec=v
            )
        ingredient = None
        if self.obj:
            folder = asset_path("assets/portions/" + self.obj)
            ingredient = read_json(folder / "properties.json")
            self.height = ingredient["height_m"]
            node = UsdGeom.Xform.Define(stage, "/World/serving")
            node.GetPrim().GetReferences().AddReference(str(folder / "model.usdc"))
            p = np.array(fn["stations"]["prep"])
            p[2] += self.height / 2 + 0.001
            node.AddTranslateOp().Set(Gf.Vec3d(*p))
            node.AddOrientOp().Set(Gf.Quatf(1))
            self.piece = self.prim("serving")
            PhysxSchema.PhysxContactReportAPI.Apply(self.piece).CreateThresholdAttr(0.0)
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(self.piece)
            rb.CreateSleepThresholdAttr(0.0)
            rb.CreateSolverPositionIterationCountAttr(16)
            self.mesh = UsdGeom.Mesh(self.prim("serving/surface"))
            self.raw = np.array(self.mesh.GetDisplayColorAttr().Get(), dtype=float)
            pts = np.array(self.mesh.GetPointsAttr().Get())
            self.pans["serving"] = SimpleNamespace(
                xyz=pts, T=np.full(len(pts), 22.0), h=0.012
            )
        water = (
            {self.goal["pan"]: k.spec["liquid_ml"]} if k.spec.get("liquid_ml") else {}
        )
        self.model = Galley(fn, plan, masses, water, ingredient)
        if self.obj and "portions" in k.spec:
            raise ValueError("choose portion or portions")
        self.batch = (
            PortionSet(self, k.spec["portions"]) if "portions" in k.spec else None
        )
        self.cooked_on = None
        self.initial_positions = {}
        self.state = {}
        self.layers = {}
        self.ovenLight = UsdLux.SphereLight.Define(stage, "/World/RackLight")
        self.ovenLight.CreateRadiusAttr(0.05)
        self.ovenLight.CreateColorAttr(Gf.Vec3f(1, 0.76, 0.42))
        self.ovenLight.CreateIntensityAttr(0.0)
        self.ovenLight.AddTranslateOp().Set(
            Gf.Vec3d(*fn.get("rack_m", self.sites[0] - [0.0, 0.0, 0.42]))
        )
        self.stock = {
            n: pose(self.prim(n))[0]
            for n in fn.get("stock", [])
            if n.lower().startswith(("cooler", "coldstock"))
        }
        self.cold_light = None
        if self.stock:
            self.cold_light = UsdLux.SphereLight.Define(stage, "/World/ColdLight")
            self.cold_light.CreateRadiusAttr(0.034)
            self.cold_light.CreateColorAttr(Gf.Vec3f(0.71, 0.88, 1.0))
            self.cold_light.CreateIntensityAttr(0.0)
            pts = np.array(list(self.stock.values()))
            anchor = pts.mean(axis=0)
            anchor[2] = pts[:, 2].max() + 0.18
            self.cold_light.AddTranslateOp().Set(Gf.Vec3d(*anchor))
        self.water_shapes = {}
        for name in self.vessels:
            v = self.vessels[name]
            surface = UsdGeom.Cylinder.Define(stage, f"/World/{name}/Liquid")
            surface.CreateRadiusAttr(0.94 * v["radius_m"])
            surface.CreateDisplayColorAttr([Gf.Vec3f(0.27, 0.44, 0.50)])
            surface.CreateDisplayOpacityAttr([0.5])
            self.water_shapes[name] = (surface, surface.AddTranslateOp())
            surface.MakeInvisible()

    def prim(self, name):
        return self.stage.GetPrimAtPath("/World/" + name)

    def portion_state(self):
        return self.batch.state() if self.batch else {}

    def baseline(self):
        self.initial_positions = {n: self.k.read(n)[0] for n in self.stock}
        self.start_supply = self.model.supplied
        self.start_drain = self.model.drained

    def command(self, name, value):
        # Called only by the private reset, readback probes and fixtures.
        d, _, linear, span = self.joints[name]
        if not 0 <= value <= 1:
            raise ValueError(value)
        d.GetStiffnessAttr().Set(520.0 if linear else 24.0)
        d.GetDampingAttr().Set(34.0 if linear else 4.0)
        d.GetTargetPositionAttr().Set(float(span * value))
        self.held.add(name)
        self.focus.add(name)

    def release(self):
        for n in self.held:
            d, _, lin, _ = self.joints[n]
            if n in self.balanced:
                d.GetTargetPositionAttr().Set(0.0)
                d.GetStiffnessAttr().Set(1.8)
                d.GetDampingAttr().Set(2.0)
            else:
                d.GetStiffnessAttr().Set(0.0)
                d.GetDampingAttr().Set(12.0 if lin else 0.04)
        self.held.clear()

    def position(self, name):
        _, (x, r), linear, target = self.joints[name]
        y, q = self.k.read(name)
        val = (
            np.linalg.norm(y - x)
            if linear
            else math.degrees(Rotation.from_matrix(q @ r.T).magnitude())
        )
        fraction = min(1.0, float(val / abs(target)))
        return 0.0 if fraction < 0.045 else fraction

    def update(self, read, dt, publish=False):
        state = {n: self.position(n) for n in self.focus}
        self.state = state
        contacts = {}
        lids = set()
        upright = {}
        dish = caught = None
        best = {}
        poses = {}
        for name, v in self.vessels.items():
            p, r = read(name)
            poses[name] = p, r
            upright[name] = float(r[2, 2])
            if upright[name] < 0.9:
                continue
            base = p + r[:, 2] * v["bottom_m"]
            distances = np.linalg.norm(np.asarray(self.sites)[:, :2] - base[:2], axis=1)
            i = int(distances.argmin())
            key = self.dials[i]
            if (
                abs(base[2] - self.sites[i][2]) < 0.014
                and distances[i] < min(best.get(key, 0.095), v["radius_m"] + 0.025)
                and (not self.induction or v["conductivity_W_mK"] >= 10)
            ):
                best[key] = distances[i]
                contacts[key] = name
            if v.get("lid"):
                delta = read(v["lid"])[0] - p
                if 0.04 < delta[2] < 0.20 and np.linalg.norm(delta[:2]) < 0.026:
                    lids.add(name)
            if (
                p[2] < self.tip[2]
                and np.linalg.norm(p[:2] - self.tip[:2]) < v["radius_m"]
            ):
                caught = name
            if self.piece and tuple(sorted((name, "serving"))) in self.k.hits:
                delta = r.T @ (read("serving")[0] - p)
                if (
                    abs(delta[2] - v["floor_m"]) < self.height + 0.009
                    and np.linalg.norm(delta[:2]) < v["radius_m"] + 0.008
                ):
                    dish = name
        self.cooked_on = dish
        self.contacts = contacts
        self.lids = lids
        m = self.model
        inside = {
            n: bool(np.linalg.norm(read(n)[0] - origin) < 0.29)
            for n, origin in self.stock.items()
        }
        m.advance(
            dt,
            state,
            contacts,
            upright,
            lids,
            dish,
            caught=caught,
            stock_inside=inside,
            supports=self.batch.measure(read, poses) if self.batch else None,
        )
        self.stats = {"flow_ml_s": m.water_flow, "burners_W": m.power}
        for name, pot in m.pots.items():
            self.pans[name].T.fill(pot.base)
        if m.food:
            self.pans["serving"].T.fill(m.food.surface)
        if publish:
            self.publish()

    def sounds(self):
        rates = {}
        for n, p in self.model.pots.items():
            if p.water_g or self.cooked_on == n:
                rates[n] = (
                    self.k.read(n)[0],
                    min(0.036, max(0.0, p.base - 60) * 0.00028),
                )
        if self.batch:
            for key, (pan, _) in self.batch.supports.items():
                food = self.model.portions[key]
                # Sizzle strength follows the evaporating damp surface.
                gain = rates.get(pan, (None, 0.0))[1] + 1.8 * food.vapor_g_s
                if gain > 0:
                    rates[pan] = (self.k.read(pan)[0], min(0.048, gain))
        if self.fn.get("hood"):
            rates["hood"] = (
                self.sites[0] + [0, 0, 0.55],
                self.state[self.fn["hood"]] * 0.009,
            )
        return rates

    def publish(self):
        m = self.model

        def show(path, active):
            if self.layers.get(path) != active:
                UsdGeom.Imageable(
                    self.stage.GetPrimAtPath(path)
                ).CreateVisibilityAttr().Set("inherited" if active else "invisible")
                self.layers[path] = active

        for item, power in zip(self.plan["burners"], m.power, strict=True):
            show(item["visual"], power > 0)
        show(self.plan["water"]["visual"], self.state[self.fn["tap"]] > 0.02)
        if self.fn.get("second_tap"):
            b = self.fn["second_tap"]
            show(b["visual"], self.state[b["id"]] > 0.02)
        self.ovenLight.GetIntensityAttr().Set(
            225.0
            if self.state[self.fn["oven"]] > 0.04
            or self.state.get(self.fn.get("oven_dial"), 0.0) > 0.03
            else 0.0
        )
        if self.cold_light:
            self.cold_light.GetIntensityAttr().Set(
                500.0 if any(self.state[n] > 0.04 for n in self.fn["cold"]) else 0.0
            )
        for name, (surface, op) in self.water_shapes.items():
            v = self.vessels[name]
            h = m.pots[name].water_g * 1e-6 / (math.pi * (0.94 * v["radius_m"]) ** 2)
            op.Set(Gf.Vec3d(0, 0, v["floor_m"] + h * 0.5))
            surface.GetHeightAttr().Set(max(h, 0.00001))
            show(str(surface.GetPath()), h > 0.00001)
        if self.batch:
            self.batch.publish()
        if self.piece:
            f = m.food
            cooked = min(1.0, max(0.0, (f.core - 35) / 38))
            rgb = self.raw * (1 - cooked * 0.20) + cooked * np.array(
                [0.15, 0.095, 0.04]
            )
            rgb = rgb * (1 - 0.84 * f.brown) + f.brown * np.array([0.156, 0.052, 0.009])
            rgb *= 1 - 0.95 * f.char
            self.mesh.GetDisplayColorAttr().Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(rgb, dtype="f"))
            )
