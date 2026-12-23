"""Overhead actuator on a material line. Native pan support, coupled thermal clock."""

import csv
import json
import time
from pathlib import Path

import numpy as np

from robokitchen.backends.isaacsim.fragments import NativePortions
from robokitchen.core import Entity, Phase, World
from robokitchen.solvers.deformable.fracture import Edge, Front

from .specimen import sample, skillet

CFG = json.loads(Path(__file__).with_name("task.json").read_text())


def stroke(b, tool, offset_mm, yaw_deg):
    theta = np.deg2rad(yaw_deg)
    n = np.array([np.cos(theta), np.sin(theta), 0.0])
    o = b.centre + n * offset_mm * 0.001
    return Front(
        b,
        Edge(
            tuple(o),
            tuple(n),
            (0.0, 0.0, 1.0),
            tool["width_mm"] * 0.001,
            CFG["blade_length_m"],
        ),
    )


class HotCut(World):
    def __init__(
        self,
        stage,
        kind,
        tool,
        warm,
        *,
        backend=NativePortions,
        offset_mm=None,
        yaw_deg=None,
    ):
        super().__init__(CFG["hz"])
        self.stage = stage
        self.backend = backend
        self.add(Entity("pan", "appliance"))
        for tag in ("sample", "positive", "negative"):
            self.add(Entity(tag, "food", kind, "pan"))
        self.heat = skillet(CFG["pan_C"])
        self.parent = sample(
            kind, CFG["warm_C"] if warm else 22.0, CFG["condition_s"] if warm else 0.0
        )
        self.bodies = [self.parent]
        self.tool = CFG["tools"][tool]
        chosen = CFG["samples"][kind].copy()
        if offset_mm is not None:
            chosen["offset_mm"] = offset_mm
        if yaw_deg is not None:
            chosen["yaw_deg"] = yaw_deg
        self.front = stroke(self.parent, self.tool, **chosen)
        if self.front.rejected:
            raise ValueError(self.front.rejected)
        self.initial = self.parent.inventory()
        self.start_J = self.heat.pan.stored() + self.initial[2]
        self.split = None
        self.wedge = None
        self.peak_mm = 0.0
        self.peak_deform_mm = 0.0
        self.steps = 0
        self.bodies_seen = 1
        self.rows = []
        self.separation = None
        self.drift_mm = 0.0
        pose = (np.array([0.0, 0.0, self.front.depth / 2 + 0.0005]), np.eye(3))
        self.motion = backend(stage, self.bodies, pose, np.zeros(6), self.parent.centre)
        self.on_close(self._dispose)
        self.support = np.zeros(1)
        self.scheduler.register(Phase.CONTROL, "actuator", self._control)
        self.scheduler.register(Phase.PHYSICS, "contact", self._physics)
        self.scheduler.register(Phase.EXCHANGE, "exchange", self._exchange)
        self.scheduler.register(Phase.OBSERVE, "report", self._read)

    def _dispose(self):
        self.motion.close()

    def _detach(self, frame, children):
        b = self.parent
        old = self.motion
        x, R = old.positions[0]
        velocity = old.velocity[0]
        centre = np.average(b.xyz, weights=b.cell_mass, axis=0)
        delta = np.max(np.abs(sum(c.inventory() for c in children) - b.inventory()))
        if delta > 1.0e-8:
            raise ValueError("Split changed tissue inventory")
        # Transfer the same rigid velocity field to both new centres.
        velocity = velocity.copy()
        velocity[:3] += np.cross(velocity[3:], R @ (centre - old.centres[0]))
        old.close()
        self.bodies = list(children)
        self.motion = self.backend(self.stage, self.bodies, (x, R), velocity, centre)
        self.separation = R @ (children[0].centre - children[1].centre)
        self.bodies_seen = 2
        self.split = {
            "tick": frame.tick,
            "inventory_jump": float(delta),
            "area_mm2": float(self.front.area * 1e6),
            "force_N": self.front.force_N,
            "volume_error_m3": float(
                sum(c.mesh.volume() for c in children) - b.mesh.volume()
            ),
            "momentum_error_Ns": float(
                np.linalg.norm(
                    sum(c.mass * v[:3] for c, v in zip(children, self.motion.velocity))
                    - b.mass * velocity[:3]
                )
            ),
        }
        self.support = np.zeros(2)
        # Equal and opposite forces at the same world point. Use only a
        # bounded fraction of the non-thermal ploughing loss for wedging.
        # Include rotation in the effective mass about the contact point.
        inverse_mass = 0.0
        for c in children:
            r = c.xyz - c.centre
            cov = (r.T * c.cell_mass) @ r
            inertia = np.eye(3) * np.trace(cov) - cov
            arm = np.cross(self.front.o - c.centre, self.front.n)
            inverse_mass += 1.0 / c.mass + arm @ np.linalg.solve(inertia, arm)
        mu = 1.0 / inverse_mass
        budget = max(0.0, self.front.work_J - self.front.damage_J - self.front.heat_J)
        J = min(mu * 0.16, np.sqrt(0.006 * budget * mu))
        self.wedge = (R @ self.front.n * J / self.dt, x + R @ self.front.o)
        self.split.update(wedge_impulse_Ns=J, kinetic_budget_J=J * J / (2 * mu))
        frame.emit("fracture", "sample", float(self.front.damage_J))

    def _control(self, frame):
        self.loads = []
        self.press = 0.0
        if self.split is not None:
            return
        f = self.front
        t = frame.tick * self.dt
        if CFG["contact_s"] < t <= CFG["load_end_s"]:
            feed, limit = frame.command
            children = f.advance(feed, limit, self.dt, self.support[0] > 0.002)
            if children is not None:
                self._detach(frame, children)
            elif f.force_N > 0:
                x, R = self.motion.positions[0]
                # A guided actuator tracks a line in the material frame.
                self.press = f.force_N
                self.loads = [(0, -self.press * (R @ f.up), x + R @ f.point)]

    def _physics(self, frame):
        release = self.wedge is not None
        if release:
            f, p = self.wedge
            self.loads = [(0, f, p), (1, -f, p)]
            self.wedge = None
        self.support = self.motion.step(frame.dt, self.loads, impulsive=release)
        self.peak_mm = max(self.peak_mm, self.motion.pen_mm)
        self.steps += self.motion.substeps
        self.motion.substeps = 0

    def _exchange(self, frame):
        contacts = []
        for j, b in enumerate(self.bodies):
            x, R = self.motion.positions[j]
            pts = []
            forces = []
            for k, f, p in self.loads:
                if k == j:
                    # Distribute edge pressure across a finite strip.
                    n = 9 if self.press else 1
                    q = R.T @ (p - x)
                    along = np.linspace(-0.44, 0.44, n) if n > 1 else [0.0]
                    for u in along:
                        pts.append(q + u * self.front.span * self.front.axis)
                        forces.append(R.T @ f / n)
            # Reaction under the loaded strip, perpendicular to the skillet.
            if self.support[j] > 0:
                height = (b.xyz + b.patch.u) @ R[2]
                layer = height < height.min() + 0.65 * b.v.pitch
                feet = b.xyz[layer]
                if self.press and pts:
                    # Project the loaded strip onto the support face.
                    feet = np.array(pts)
                    feet += (height.min() - feet @ R[2])[:, None] * R[2]
                else:
                    # Support gravity over the low face, not a single vertex.
                    feet = feet[
                        np.linspace(0, len(feet) - 1, min(6, len(feet)), dtype=int)
                    ]
                pts.extend(feet)
                forces.extend([R[2] * float(self.support[j]) / len(feet)] * len(feet))
            u = b.deform(frame.dt, pts, forces)
            self.peak_deform_mm = max(
                self.peak_deform_mm, float(np.linalg.norm(u, axis=1).max() * 1e3)
            )
            contacts.append((b, (x, R), self.support[j]))
        self.heat.advance(frame.dt, contacts)

    def _read(self, frame):
        if self.split is not None:
            centres = [
                x + R @ b.centre
                for b, (x, R) in zip(self.bodies, self.motion.positions)
            ]
            relative = centres[0] - centres[1]
            self.drift_mm = max(
                self.drift_mm, float(np.linalg.norm(relative - self.separation)) * 1000
            )
        f = self.front
        totals = sum(b.inventory() for b in self.bodies)
        heat_error = (
            self.heat.pan.stored()
            + totals[2]
            - self.start_J
            + self.heat.out_J
            - f.heat_J
        )
        mass_error = totals[1] + self.heat.vapour_kg - self.initial[1]
        row = {
            "drift_mm": self.drift_mm,
            "t": frame.tick * self.dt,
            "bodies": len(self.bodies),
            "support_N": float(self.support.sum()),
            "applied_N": self.press,
            "damage": f.fraction,
            "cut_mm": f.travel * 1e3,
            "work_J": f.work_J,
            "heat_J": f.heat_J,
            "pan_to_food_J": self.heat.into_food_J,
            "area_mm2": self.heat.area_m2 * 1e6,
            "exposed_mm2": sum(b.v.exposed_m2.sum() for b in self.bodies) * 1e6,
            "energy_residual_J": heat_error,
            "water_residual_kg": mass_error,
            "peak_C": max(b.v.T.max() for b in self.bodies),
            "local_mm": max(
                np.linalg.norm(b.patch.u, axis=1).max() for b in self.bodies
            )
            * 1000,
        }
        self.rows.append(row)
        frame.observations.update(row)

    def step(self):
        t = (self.tick + 1) * self.dt - CFG["contact_s"]
        feed = max(0.0, t) * CFG["feed_m_s"]
        effort = self.tool["load_N"] * np.clip(t / 0.08, 0, 1)
        return self.advance((feed, effort))

    def result(self):
        return {
            "split": self.split,
            "substeps": self.steps,
            "entities": self.bodies_seen,
            "support_peak_N": max(r["support_N"] for r in self.rows),
            "peak_deform_mm": self.peak_deform_mm,
            "peak_overlap_mm": self.peak_mm,
            "max_energy_residual_J": max(
                abs(r["energy_residual_J"]) for r in self.rows
            ),
            "max_water_residual_kg": max(
                abs(r["water_residual_kg"]) for r in self.rows
            ),
            "final": self.rows[-1],
            "resistance_N": self.front.resistance_N,
            "fracture_J": self.front.damage_J,
            "bonds_removed": self.front.cut_sites,
        }


def variants():
    for kind in CFG["samples"]:
        for tool, warm in (("turner", False), ("turner", True), ("knife", False)):
            yield f"{kind}-{'warm' if warm else 'cold'}-{tool}", kind, tool, warm


class Capture:
    """Store deformed display geometry and the proxy at creation, separately."""

    def __init__(self):
        self.static = {}
        self.frames = {}

    def record(self, t):
        def keep(key, value):
            self.frames.setdefault(key, []).append(np.asarray(value, dtype=np.float32))

        for j, (b, pose, key) in enumerate(
            zip(t.bodies, t.motion.positions, ("a", "b") if t.split else ("whole",))
        ):
            x, R = pose
            u = b.displacement()
            rest, faces = b.binding()[:2]
            v = rest + u
            if key not in self.static:
                self.static[key + "_f"] = faces
                self.static[key + "_proxy"] = t.motion.proxies[j]
            keep(key + "_pose", np.c_[R, x])
            keep(key + "_xyz", v @ R.T + x)
            keep(key + "_mm", 1000 * np.linalg.norm(u, axis=1))
        if not t.split:
            x, R = t.motion.positions[0]
            f = t.front
            keep("edge", np.array([x + R @ f.point, R @ f.n, R @ f.axis, R @ f.up]))
        keep(
            "trace",
            [
                t.tick * t.dt,
                t.press,
                t.front.travel,
                t.rows[-1]["local_mm"],
                t.rows[-1]["peak_C"],
                t.rows[-1]["pan_to_food_J"],
            ],
        )

    def write(self, path):
        np.savez_compressed(path, **self.static, **self.frames)


def run(stage, out):
    out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    clock = []
    for label, kind, tool, warm in variants():
        start = time.perf_counter()
        with HotCut(stage, kind, tool, warm) as t:
            cap = Capture()
            core_s = 0.0
            for _ in range(round(CFG["duration_s"] * CFG["hz"])):
                before = time.perf_counter()
                t.step()
                core_s += time.perf_counter() - before
                cap.record(t)
            row = t.result()
            row["wall_s"] = time.perf_counter() - start
            row["solver_s"] = core_s
            row["solver_rtf"] = CFG["duration_s"] / core_s
            summaries[label] = row
            clock.extend(dict(trial=label, **r) for r in t.rows)
            print(
                "COOK TRIAL",
                label,
                row["entities"],
                row["peak_overlap_mm"],
                row["final"]["drift_mm"],
                flush=True,
            )
            cap.write(out / (label + ".npz"))
        (out / "summary.json").write_text(
            json.dumps(summaries, indent=2, allow_nan=False) + "\n"
        )
    with (out / "clock.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(clock[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(clock)
    print("COOK hot cut", len(summaries), flush=True)
