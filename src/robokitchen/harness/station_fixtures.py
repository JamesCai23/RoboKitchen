"""Private fixtures. Drives and load springs never enter the policy workspace."""

import numpy as np


class Grip:
    def __init__(self, k):
        from pxr import PhysicsSchemaTools

        self.k = k
        self.uid = PhysicsSchemaTools.sdfPathToInt("/World/serving")
        self.pos, R = k.read("serving")
        # Four soft contacts oppose tilt. A single force applied away from
        # the centre of mass can turn the slice on edge during transport.
        self.offset = np.array(
            [[0.013, 0, 0], [-0.013, 0, 0], [0, 0.013, 0], [0, -0.013, 0]]
        )
        self.last = self.pos + self.offset @ R.T
        self.mass = k.live.model.food.p["grams"] * 0.001

    def __call__(self):
        import carb

        k = self.k
        p, R = k.read("serving")
        sites = p + self.offset @ R.T
        v = (sites - self.last) * (60 * k.substeps)
        self.last = sites
        forces = (
            self.mass
            * 0.25
            * (710 * (self.pos + self.offset - sites) - 46 * v + [0, 0, 9.81])
        )
        forces *= min(1, 1.4 / max(1e-9, np.linalg.norm(forces, axis=1).sum()))
        for site, f in zip(sites, forces):
            k.sim.apply_force_at_pos(
                k.sid, self.uid, carb.Float3(*f), carb.Float3(*site), "Force"
            )


def move(k, dest, tick):
    grip = Grip(k)
    v = k.live
    if dest == "serve":
        end = np.array(v.fn["stations"]["serve"], dtype=float)
    else:
        p, r = k.read(dest)
        end = p + r[:, 2] * v.vessels[dest]["floor_m"]
    end[2] += v.height / 2 + 0.002
    height = max(1.156, grip.pos[2] + 0.16, end[2] + 0.16)
    k.apply_loads = grip
    try:
        for point in [np.r_[grip.pos[:2], height], np.r_[end[:2], height], end, end]:
            a = grip.pos
            for u in np.linspace(
                0.0, 1.0, max(5, round(4 + np.linalg.norm(a - point) * 49))
            ):
                grip.pos = a + (point - a) * u * u * (3 - 2 * u)
                tick()
    finally:
        del k.apply_loads
    for _ in range(10):
        tick()


def exercise(k, spec, rows, tick):
    d = k.live
    g = spec["goal"]
    kind = g["type"]

    def hold(n):
        for _ in range(n):
            tick()

    def until(test, n):
        for _ in range(n):
            if test(rows[-1]):
                return
            tick()
        print("FIXTURE_LIMIT", kind, str(rows[-1])[:500], flush=True)

    def setpoint(key, level, n=0):
        d.command(key, level)
        hold(n)

    if kind in ("access", "wash", "cold", "oven"):
        for name in g["order"]:
            setpoint(name, 0.82, 57 if kind == "cold" else 38)
            setpoint(name, 0, 36)
        if kind == "cold":
            hold(120)
        if kind == "wash":
            setpoint(g["switch"], 0.9, round(20 * g["wash_s"]) + 15)
            setpoint(g["switch"], 0, 22)
        if kind == "oven":
            setpoint(g["switch"], 0.91)
            until(
                lambda r: (
                    r["oven_C"] >= g["air_C"][0] + 5 and r["rack_C"] > g["rack_C"]
                ),
                2600,
            )
            setpoint(g["switch"], 0, 24)
        if kind == "access" and g.get("leave"):
            setpoint(g["leave"], 0.74, 32)
    if "first_ml" in g:
        key = d.fn["tap"]
        for volume in (g["first_ml"] + 22, sum(g["volume_ml"]) / 2 - 11):
            setpoint(key, 0.85)
            until(lambda r: r["water_ml"] >= volume, 400)
            setpoint(key, 0, 41)
        hold(50)
    if kind in ("dish", "temper"):
        key = g["dial"]
        setpoint(key, 0.97)
        if kind == "temper":
            until(lambda r: r["pan_C"] > g["pan_C"][0] + 1.5, 3600)
            setpoint(key, 0.21, 35)
            setpoint(key, 0.0, 20)
        else:
            target = g["target_C"]
            pot = d.model.pots[g["pan"]]
            until(lambda r: r["pan_C"] >= target - 1, 5000)
            level = np.clip((target - 22) * 2.7 / g["full_W"], 0.085, 0.64)
            setpoint(key, level)
            move(k, g["pan"], tick)
            for _ in range(2300):
                r = rows[-1]
                if (
                    r["dwell_s"] >= g["contact_s"] + 0.3
                    and r["core_C"] > g["serve_C"] + 4
                    and r["soft"] >= g["soft"]
                    and r["brown"] >= g["brown"][0] + 0.01 * (g["brown"][0] > 0)
                    and (g["method"] != "simmer" or r["steam_g"] > 0.5)
                ):
                    break
                if r["on"] != g["pan"] and r["dwell_s"] == 0.0:
                    break
                # A latent heat load must be supplied after reaching the boiling
                # plateau. A purely proportional controller stops just below it.
                vapor_W = (
                    92.0 if g["method"] == "simmer" and r["steam_g"] < 1.5 else 0.0
                )
                level = (
                    max(0.0, target - 22) * 2.6
                    + max(0.0, target - r["surface_C"])
                    + 60 * (target - pot.base)
                    + vapor_W
                ) / g["full_W"]
                setpoint(key, float(np.clip(level, 0.07, 0.97)))
                tick()
            setpoint(key, 0, 18)
            move(k, "serve", tick)
    if kind == "plate":
        move(k, "serve", tick)
    d.release()
    return "Measured PhysX joints and bounded force grip"
