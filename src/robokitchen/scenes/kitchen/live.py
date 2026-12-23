"""Interactive appliance state, driven by the measured PhysX control poses."""

import numpy as np
from pxr import UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from robokitchen.behaviors.appliances import induction
from robokitchen.behaviors.appliances.sink import Sink
from robokitchen.behaviors.appliances.stove import Combustion, grab, prim
from robokitchen.materials import metal
from robokitchen.renderers.visual.burners import Jets
from robokitchen.solvers.thermal.metal import Pan
from robokitchen.solvers.thermal.thermo import REF

from .surfaces import bound_spec


def pose(p):
    m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)
    return np.array(m.ExtractTranslation()), np.array(m.ExtractRotationMatrix()).T


def opening(reference, actual, axis, limit):
    r = Rotation.from_matrix(reference.T @ actual)
    return float(np.clip(r.as_rotvec(degrees=True)[axis], 0, limit))


class LiveKitchen:
    def __init__(self, stage):
        self.elapsed = 0.0
        self.stage = stage
        stove = prim(stage, "range")
        self.dials = [
            p.name for p in stove.GetRelationship("thermal:dials").GetTargets()
        ]
        self.sites = np.stack(
            [
                pose(stage.GetPrimAtPath(p))[0]
                for p in stove.GetRelationship("thermal:sites").GetTargets()
            ]
        )
        self.induction = stove.GetAttribute("thermal:technology").Get() == "induction"
        self.gas = (
            None
            if self.induction
            else Combustion(
                stove,
                dict(
                    dials=self.dials,
                    threshold_deg=grab(stove, "thermal:ignitionDegrees"),
                    full_deg=grab(stove, "thermal:fullScaleDegrees"),
                ),
            )
        )
        self.transfer = 0.84 if self.induction else grab(stove, "thermal:transfer")
        self.jets = None if self.induction else Jets(stage)
        if self.induction:
            self.rated_W = grab(stove, "thermal:maxPowerW")
            for path in stove.GetRelationship("thermal:sites").GetTargets():
                UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
        self.sink = Sink(stage)
        self.valves = {}
        self.doors = {}
        self.goal = {}
        self.rest = {}
        for k in ("fridge", "freezer"):
            self.doors[k] = UsdPhysics.DriveAPI.Get(
                prim(stage, k + "/joint"), "angular"
            )
            self.rest[k] = pose(prim(stage, k))[1]
        self.targets = {}
        for name in self.dials + ["tap"]:
            obj = prim(stage, name)
            j = obj.GetChild("joint")
            drive = UsdPhysics.DriveAPI.Get(j, "angular")
            self.rest[name] = pose(obj)[1]
            limit = grab(j, "physics:upperLimit")
            self.valves[name] = (drive, limit)
            self.targets[name] = 0.0
            # Setpoints drive real joints. A blocked control cannot open the model valve.
            drive.CreateStiffnessAttr().Set(1.35)
            drive.CreateDampingAttr().Set(0.082)
            drive.CreateMaxForceAttr().Set(0.45)
            drive.CreateTargetPositionAttr().Set(0.0)
        p, r = pose(prim(stage, "faucet"))
        self.tip = r.T @ (pose(prim(stage, "water"))[0] - p)
        self.drain = prim(stage, "basin").GetAttribute("plumbing:drainOpen")
        self.light = prim(stage, "lights/cold").GetAttribute("inputs:intensity")
        self.pans = {}
        for k in ["skillet", "wok"]:
            obj = prim(stage, k)
            spec = bound_spec(obj, k)
            self.pans[k] = Pan(spec, lambda r: metal.profile(k, r, spec))
        self.stats = {}

    def free_door(self, name):
        if name in self.doors:
            drive = self.doors[name]
            drive.GetStiffnessAttr().Set(0.0)
            drive.GetDampingAttr().Set(2.65)
            self.goal.pop(name, None)

    def set(self, name, value):
        if name in self.doors:
            drive = self.doors[name]
            self.goal[name] = value * 101.0
            drive.GetMaxForceAttr().Set(14.0)
            drive.GetDampingAttr().Set(13.0)
            drive.GetStiffnessAttr().Set(58.0)
            return
        if name == "drain":
            self.drain.Set(float(value))
            return
        drive, limit = self.valves[name]
        self.targets[name] = float(np.clip(value, 0, 1))
        drive.GetTargetPositionAttr().Set(self.targets[name] * limit)

    def publish(self):
        if self.jets is not None:
            self.jets.draw(self, self.surfaces)
        self.sink.publish()
        self.light.Set(4800.0 if self.opened else 0.0)

    def update(self, read, dt, *, publish=True):
        if not dt:
            return
        self.elapsed += dt
        rot = {k: opening(self.rest[k], read(k)[1], 2, 107.0) for k in self.doors}
        for name, target in self.goal.items():
            drive = self.doors[name]
            # Advance the reference no faster than the physical hinge can follow.
            angle = rot[name]
            drive.GetTargetPositionAttr().Set(
                float(np.clip(target, angle - 12.0, angle + 12.0))
            )
        for name, (_, limit) in self.valves.items():
            rot[name] = opening(
                self.rest[name], read(name)[1], 0 if name == "tap" else 1, limit
            )
        angles = [rot[k] for k in self.dials]
        here = {k: read(k) for k in self.pans}
        if self.induction:
            weights = [
                induction.coupling(pan, self.sites, here[k], self.transfer)
                for k, pan in self.pans.items()
            ]
            self.fire = induction.supply(
                angles,
                weights,
                self.rated_W,
                [self.valves[key][1] for key in self.dials],
            )
        else:
            self.fire = self.gas.burn(dt, angles)
            weights = [
                pan.flame_map(self.sites, here[k], self.transfer)
                for k, pan in self.pans.items()
            ]
        budget = np.maximum(1.0, sum(a.sum(axis=1) for a in weights) / self.transfer)
        surfaces = []
        for (k, pan), w in zip(self.pans.items(), weights):
            pan.power[:] = (self.fire["power_W"] / budget) @ w
            pan.advance(dt, REF)
            surfaces.append(
                (
                    *here[k],
                    lambda r, k=k: np.where(
                        r <= self.pans[k].spec["radius_m"],
                        metal.profile(k, r, self.pans[k].spec)
                        - self.pans[k].spec["thickness_m"],
                        1.0,
                    ),
                )
            )
        self.surfaces = surfaces
        p, r = read("faucet")
        water = self.sink.step(dt, rot["tap"], p + r @ self.tip)
        self.opened = any(rot[k] > 5 for k in self.doors)
        if publish:
            self.publish()
        self.stats = dict(
            degrees={n: round(x, 2) for n, x in rot.items()},
            targets=dict(self.targets),
            burners_W=np.round(self.fire["power_W"], 1).tolist(),
            pans_C={
                n: round(float(np.average(t.T, weights=t.cap)), 2)
                for n, t in self.pans.items()
            },
            drain=self.drain.Get(),
            **{
                n: round(float(water[n]), 4)
                for n in [
                    "flow_ml_s",
                    "supplied_ml",
                    "drained_ml",
                    "volume_ml",
                    "residual_ml",
                    "missed_ml",
                    "overflow_ml",
                    "airborne_ml",
                ]
            },
        )
