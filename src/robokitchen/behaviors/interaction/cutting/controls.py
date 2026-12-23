"""Prescribed stationary support for material tests. No native rigid dynamics."""

import json
from pathlib import Path

import numpy as np

from .specimen import sample, skillet
from .trial import CFG


class Fixture:
    def __init__(self, stage, bodies, pose, velocity, old_centre):
        self.bodies = bodies
        self.centres = [b.centre for b in bodies]
        self.proxies = [b.surface()[0] for b in bodies]
        self.positions = [
            (np.array([0.0, 0.0, -b.mesh.bounding_box()[2]]), np.eye(3)) for b in bodies
        ]
        self.velocity = [np.zeros(6) for _ in bodies]
        self.substeps = 0
        self.pen_mm = 0.0

    def step(self, dt, loads, *, impulsive=False):
        support = np.asarray([b.mass * 9.81 for b in self.bodies])
        for i, f, p in loads:
            support[i] -= min(float(f[2]), 0.0)
        return support

    def close(self):
        pass


def deformation(kind, warm, *, lock=False):
    # Identical closed thermodynamic conditioning, duration and external loads.
    b = sample(kind, CFG["warm_C"] if warm else 22, CFG["condition_s"] if warm else 0)
    h = skillet(CFG["pan_C"])
    z = -b.mesh.bounding_box()[2]
    centre = b.centre.copy()
    centre[0] += 0.003
    p = np.array([centre + [0, 0, z], centre - [0, 0, z]])
    ref = b.inventory()
    start = h.pan.stored() + b.v.stored()
    xp = np.linalg.norm((b.xyz - p[0])[:, :2], axis=1)
    peak = area = far = 0.0
    for tick in range(22):
        if not lock:
            if tick < 10:
                b.deform(0.02, p, np.array([[0, 0, -0.9], [0, 0, 0.9]]))
            else:
                b.deform(0.02, [], [])
        h.advance(
            0.02, [(b, ([0.0, 0.0, z], np.eye(3)), 0.9 if tick < 10 else b.mass * 9.81)]
        )
        if tick == 9:
            norm = np.linalg.norm(b.patch.u, axis=1)
            peak = norm[xp < 0.004].max() * 1e3
            far = norm[xp > 0.012].mean() * 1e3
            area = h.area_m2 * 1e6
    residual = h.pan.stored() + b.v.stored() + h.out_J - start
    return {
        "peak_mm": peak,
        "unloaded_mm": np.linalg.norm(b.patch.u[xp < 0.004], axis=1).max() * 1e3,
        "distant_mean_mm": far,
        "contact_mm2": area,
        "food_J": h.into_food_J,
        "water_kg": b.v.water.sum() + h.vapour_kg - ref[1],
        "error_J": residual,
    }


def run():
    result = {}
    for kind in CFG["samples"]:
        response = {}
        for warm in (False, True):
            label = "warm" if warm else "cold"
            live, locked = deformation(kind, warm), deformation(kind, warm, lock=True)
            if not (
                live["peak_mm"] > live["distant_mean_mm"]
                and live["peak_mm"] > live["unloaded_mm"]
                and abs(live["error_J"]) < 1e-6
                and abs(live["water_kg"]) < 1.0e-10
            ):
                raise ValueError((kind, label, live))
            response[label] = {
                "free": live,
                "fixed": locked,
                "delta_J": live["food_J"] - locked["food_J"],
            }
        if response["warm"]["free"]["peak_mm"] <= response["cold"]["free"]["peak_mm"]:
            raise ValueError("Hot sample did not soften")
        result[kind] = response
        print(
            kind, [(k, d["free"]["peak_mm"], d["delta_J"]) for k, d in response.items()]
        )
    out = Path("runs/controls")
    out.mkdir(parents=True, exist_ok=True)
    (out / "controls.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
