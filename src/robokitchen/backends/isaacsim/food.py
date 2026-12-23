"""Live food shares the robot's PhysX scene, contact stream and hot metal grids."""

from dataclasses import dataclass

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt

from robokitchen.behaviors.cooking.portion import HotSurface
from robokitchen.behaviors.interaction.cutting.contact import press
from robokitchen.behaviors.interaction.cutting.specimen import sample
from robokitchen.scenes.kitchen.live import pose

from .native import body


def vectors(x):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x, dtype="f"))


@dataclass
class Piece:
    tissue: object
    center: np.ndarray
    visual: object
    color: object
    raw: np.ndarray
    front: object = None
    support: float = 0.0

    def __post_init__(self):
        v = self.tissue.binding()[0] - self.center
        self.bounds_m = np.max(np.abs(v), axis=0)

    def paint(self):
        b = self.tissue
        _, _, idx, weights = b.binding()
        self.visual.GetPointsAttr().Set(vectors(b.surface()[0] - self.center))
        cooked = b.v.brown * 0.72 + b.v.char * 0.25 + b.v.soft * 0.09
        u = np.clip((cooked[idx] * weights).sum(1), 0, 1)[:, None]
        self.color.Set(vectors(self.raw * (1 - u) + np.array([0.13, 0.04, 0.012]) * u))


class Food:
    def __init__(self, stage, layout):
        self.stage = stage
        self.pieces = {}
        self.surfaces = {}
        self.steam = {}
        self.events = []
        self.peak_deform_mm = 0.0
        self.peak_force = 0.0
        self.serial = 0
        self.pending = set()
        self.edge_gaps = {}
        for key, entry in layout.items():
            tissue = sample(entry["kind"])
            base, r = pose(stage.GetPrimAtPath("/World/" + entry["support"]))
            z = 0.032 if entry["support"] == "board" else 0.004
            offset = z - float(tissue.binding()[0][:, 2].min()) + 0.0008
            self.add(key, tissue, base + r @ np.array([*entry["xy_m"], offset]), r)

    def add(self, key, b, x, r):
        v, faces = b.surface()
        c = b.centre
        prim = body(
            self.stage, key, x + r @ c, r, b.mass, [b.binding()[0] - c], (v - c, faces)
        )
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rb.CreateSleepThresholdAttr(0.0)
        rb.CreateMaxDepenetrationVelocityAttr(0.15)
        rb.CreateSolverPositionIterationCountAttr(16)
        for child in prim.GetChildren():
            if child.HasAPI(UsdPhysics.CollisionAPI):
                col = PhysxSchema.PhysxCollisionAPI.Apply(child)
                col.CreateContactOffsetAttr(0.0002)
                col.CreateRestOffsetAttr(0.0)
        visual = UsdGeom.Mesh(prim.GetChild("surface"))
        color = visual.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
        labels = b.labels[b.binding()[2][:, 0]]
        palette = {
            "skin": [0.028, 0.126, 0.022],
            "seed": [0.94, 0.8, 0.46],
            "gill_band": [0.18, 0.072, 0.035],
            "stem": [0.84, 0.68, 0.47],
            "pellicle": [0.46, 0.215, 0.076],
            "cap": [0.76, 0.55, 0.32],
        }
        raw = np.tile([0.79, 0.84, 0.47], (len(v), 1))
        for label, value in palette.items():
            raw[labels == label] = value
        piece = Piece(b, c, visual, color, raw)
        self.pieces[key] = piece
        piece.paint()
        return prim

    def split(self, key, parts, x, r):
        old = self.pieces.pop(key)
        parent = self.stage.GetPrimAtPath("/World/" + key)
        rigid = UsdPhysics.RigidBodyAPI(parent)
        linear = np.array(rigid.GetVelocityAttr().Get())
        angular = np.array(rigid.GetAngularVelocityAttr().Get())
        jump = max(abs(sum(p.inventory() for p in parts) - old.tissue.inventory()))
        if jump > 1e-8:
            raise ValueError("Food inventory changed on fracture")
        self.stage.RemovePrim(parent.GetPath())
        self.serial += 1
        children = []
        for i, b in enumerate(parts):
            name = f"fragment_{self.serial}_{i}"
            children.append(name)
            self.pending.add(name)
            prim = self.add(name, b, x, r)
            v = linear + np.cross(np.radians(angular), r @ (b.centre - old.center))
            api = UsdPhysics.RigidBodyAPI(prim)
            api.CreateVelocityAttr(Gf.Vec3f(*map(float, v)))
            api.CreateAngularVelocityAttr(Gf.Vec3f(*map(float, angular)))
        self.events.append(
            {
                "source": key,
                "children": children,
                "inventory_error": float(jump),
                "work_J": old.front.work_J,
                "plane_m": old.front.o.tolist(),
            }
        )

    def near_edge(self, k, loaded=False):
        p, r = k.read("knife")
        # PhysX registers a new fragment on the next simulate/fetch pair.
        if self.pending:
            return True
        # Project each actual collision hull's enclosing box onto the edge
        # frame. An upright blade lifted above both fragments should no
        # longer force the whole kitchen to run at 240 Hz.
        previous = self.edge_gaps
        self.edge_gaps = {}
        close = False
        for key, part in self.pieces.items():
            pos, axes = k.read(key)
            x, y, z = r.T @ (pos - p)
            if abs(x) > 0.09 or not -0.03 < y < 0.38:
                continue
            height = np.abs(r[:, 2] @ axes) @ part.bounds_m
            gap = abs(z + 0.04) - height
            self.edge_gaps[key] = gap
            # Align the high-rate window with approach, including rotation
            # of both the blade and the support. Keep two ticks of lookahead.
            # Reserve 8 mm on first entry, 2 mm with no closing motion.
            last = previous.get(key)
            margin = 0.008 if last is None or loaded else 0.002 + 2 * max(0, last - gap)
            close |= bool(gap <= margin)
        return close

    def advance(self, k, dt):
        self.pending.clear()
        if not self.surfaces:
            self.surfaces = {name: HotSurface(pan) for name, pan in k.live.pans.items()}
        before = {name: v.vapour_kg for name, v in self.surfaces.items()}
        for heat in self.surfaces.values():
            heat.area_m2 = 0.0
        for key, obj in list(self.pieces.items()):
            b = obj.tissue
            p, r = k.read(key)
            x = p - r @ obj.center
            touches = {
                next(a for a in pair if a != key): (
                    impulse / dt,
                    r.T @ (np.asarray(point) - x),
                )
                for pair, (impulse, point) in k.hits.items()
                if key in pair
            }
            supports = {
                name: f
                for name, (f, _) in touches.items()
                if name in ("skillet", "wok", "board")
            }
            holder = max(supports, key=supports.get, default=None)
            obj.support = supports.get(holder, 0.0)
            points = []
            loads = []
            for name, (force, point) in touches.items():
                direction = obj.center - point
                direction /= max(1e-6, np.linalg.norm(direction))
                if name in supports or name == "knife":
                    direction = r[2] if name in supports else -r[2]
                points.append(point)
                loads.append(direction * force)
            if "knife" in touches and holder:
                f, pt = touches["knife"]
                self.peak_force = max(self.peak_force, f)
                knife, rot = k.read("knife")
                obj.front, parts = press(
                    b, obj.front, (r.T @ (knife - x), r.T @ rot), pt, f, obj.support, dt
                )
                if parts:
                    self.split(key, parts, x, r)
                    continue
            u = b.deform(dt, points, loads)
            self.peak_deform_mm = max(
                self.peak_deform_mm, float(np.linalg.norm(u, axis=1).max() * 1000)
            )
            if holder in self.surfaces:
                heat = self.surfaces[holder]
                pos, rot = k.read(holder)
                rel = rot.T @ (x - pos)
                rel[2] -= heat.pan.spec["thickness_m"]
                heat.exchange(b, (rel, rot.T @ r), obj.support, dt)
            else:
                b.v.step(dt, b.v.exposed_m2 * 11 * (22 - b.v.T))
        self.steam = {
            n: (v.vapour_kg - before[n]) / dt for n, v in self.surfaces.items()
        }

    def report(self):
        return {
            "pieces": {
                key: {
                    "kind": p.tissue.kind,
                    "mean_C": float(p.tissue.v.T.mean()),
                    "peak_C": float(p.tissue.v.T.max()),
                    "grams": p.tissue.mass * 1000,
                    "support_N": p.support,
                    "cut_fraction": p.front.fraction if p.front else 0.0,
                }
                for key, p in self.pieces.items()
            },
            "splits": list(self.events),
            "contact_m2": {name: h.area_m2 for name, h in self.surfaces.items()},
            "pan_J": {name: h.into_food_J for name, h in self.surfaces.items()},
            "deformation_mm": self.peak_deform_mm,
            "knife_N": self.peak_force,
        }
