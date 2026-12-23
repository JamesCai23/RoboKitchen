"""Trusted feasibility checks, never imported by an episode or robot workspace.

A positive here means the environment can reach the specified physical goal.
These controls are deliberately privileged and are not robot policies.
"""

import numpy as np


class ForceGrip:
    """Force-only spring grasp of one portion for board transport tests."""

    def __init__(self, k, key):
        from pxr import PhysicsSchemaTools as T

        self.k = k
        self.key = key
        self.id = T.sdfPathToInt("/World/" + key)
        self.last, self.axes = k.read(key)
        self.mass = k.food.pieces[key].tissue.mass
        self.target = self.last.copy()

    def __call__(self):
        import carb

        pos, _ = self.k.read(self.key)
        v = (pos - self.last) * 60 * self.k.substeps
        self.last = pos
        f = self.mass * (720 * (self.target - pos) - 46 * v + [0, 0, 9.81])
        f *= min(1.0, 1.0 / max(np.linalg.norm(f), 1.0e-8))
        self.k.sim.apply_force_at_pos(
            self.k.sid, self.id, carb.Float3(*f), carb.Float3(*pos), "Force"
        )


def carry(k, key, dest, xy, tick):
    grip = ForceGrip(k, key)
    base, R = k.read(dest)
    floor = {"board": 0.032, "bowl": 0.008, "wok": 0.004, "skillet": 0.004}[dest]
    end = base + R @ np.array([*xy, floor + 0.009])
    start = grip.last.copy()
    cross = (end[0] < -1.0) != (start[0] < -1.0)
    z = 1.235 if cross else 1.123 if dest == "bowl" else start[2] + 0.088
    via = [np.r_[start[:2], z]]
    if cross:
        waypoints = [[-0.84, -0.055, z], [-1.411, -0.24, z]]
        via.extend(waypoints if end[0] < -1.0 else waypoints[::-1])
    via.extend([np.r_[end[:2], z], end, end])
    k.apply_loads = grip
    try:
        for point in via:
            prev = grip.target.copy()
            n = max(5, int(2 + np.linalg.norm(point - prev) * 48))
            for a in np.linspace(0, 1, n):
                grip.target = prev + (point - prev) * (a * a * (3 - 2 * a))
                tick()
    finally:
        del k.apply_loads
    for _ in range(9):
        tick()
    print("MOVE", key, dest, np.round(k.read(key)[0] - end, 4), flush=True)


def run(k, spec, rows, tick):
    if getattr(k, "independent", False):
        from .station_fixtures import exercise

        return exercise(k, spec, rows, tick)

    goal = spec.get("goal", {})
    kind = goal.get("type")
    if kind == "board":
        targets = goal["targets_m"]
        if len(targets) > 1:
            carry(k, "cap", "board", [0.0, -0.010], tick)
        for key in targets:
            carry(k, key, "board", targets[key], tick)
        return "bounded external force"
    if "opening_deg" in spec:
        k.live.set("fridge", 0.0)
        k.live.set("freezer", 0.0)
        for _ in range(44):
            tick()
        k.live.free_door("fridge")
        k.live.free_door("freezer")
        return "door hinge drive, released before scoring"
    for drive, _ in k.live.valves.values():
        drive.GetStiffnessAttr().Set(1.35)
        drive.GetDampingAttr().Set(0.082)
    if kind == "faucet":
        k.live.set("tap", 0.0)
        for _ in range(22):
            tick()
        for key in spec["food"]:
            carry(k, key, "bowl", [0, 0], tick)
        for _ in range(1500):
            if rows[-1]["water_ml"]["volume"] < goal["max_remaining_ml"]:
                break
            tick()
        return "tap joint drive and portion transport"
    if kind == "cook":
        return cook(k, spec, rows, tick)
    if kind != "preheat":
        raise ValueError(kind)
    slots = {"skillet": 0, "wok": 2}
    state = {}
    for i in range(spec["max_steps"] - len(rows) - 40):
        last = rows[-1]
        commands = {}
        t = last["pan_C"]
        if t["skillet"] >= 98 and t["wok"] >= 65:
            break
        if t["skillet"] < 100:
            commands["skillet"] = 1.0
        if t["skillet"] >= 52 and t["wok"] < 67:
            commands["wok"] = 1.0
        for name, idx in slots.items():
            value = commands.get(name, 0.0)
            if state.get(name) != value:
                k.live.set(k.live.dials[idx], value)
                state[name] = value
        tick()
        if i % 400 == 0:
            print(
                "WARM",
                i / 20,
                rows[-1]["pan_C"],
                rows[-1]["burner_W"],
                {
                    key: [
                        round(v[f], 4) for f in ("mean_C", "soft", "brown", "max_char")
                    ]
                    for key, v in rows[-1]["pieces"].items()
                },
                flush=True,
            )
    for name in k.live.dials:
        k.live.set(name, 0.0)
    for _ in range(18):
        tick()
    return "burner joint drive, live pan and tissue integration"


def cook(k, spec, rows, tick):
    g = spec["goal"]
    hz = spec["control_hz"]
    slots = {"skillet": 0, "wok": 2}
    state = {}
    admitted = {}
    targets = g["targets"]

    def heat(pan, value):
        if state.get(pan) != value:
            k.live.set(k.live.dials[slots[pan]], value)
            state[pan] = value

    def report():
        print(
            "COOK",
            round(len(rows) / hz, 1),
            rows[-1]["pan_C"],
            rows[-1]["burner_W"],
            {
                key: [v["support"]]
                + [round(v[f], 4) for f in ("mean_C", "soft", "brown", "max_char")]
                for key, v in rows[-1]["pieces"].items()
            },
            flush=True,
        )

    while len(rows) / hz < g["deadline_s"] - 25:
        t = len(rows) / hz
        if len(rows) % 400 == 0:
            report()
        last = rows[-1]
        active = set()
        for key, target in targets.items():
            pan = target["support"]
            value = last["pan_C"][pan]
            if key not in admitted:
                if (
                    "stagger_s" in g
                    and key == "cap"
                    and t - admitted.get("green", 1e6) < 14
                ):
                    continue
                if pan == "wok" and len(targets) > 1 and t < 179:
                    continue
                a, b = g["entry_C"][pan]
                if a + 9 <= value < b - 2:
                    heat(pan, 0.0)
                    carry(
                        k,
                        key,
                        pan,
                        (
                            [0.037 if key == "green" else -0.037, 0]
                            if len(targets) > 1 and len(g["entry_C"]) == 1
                            else [0.0, 0.0]
                        ),
                        tick,
                    )
                    admitted[key] = len(rows) / hz
                    report()
                    if not any(
                        pan in row["pieces"][key]["support"] for row in rows[-6:]
                    ):
                        return "failed pan admission"
                    break
                active.add(pan)
                heat(pan, 1.0 if value < a + 9 else 0.0)
            else:
                p = last["pieces"][key]
                if (
                    p["max_char"] >= target["max_char"]
                    or p["brown"] > target["max_brown"]
                ):
                    report()
                    return "missed thermal window"
                if (
                    not all(p[f] >= target[f] for f in ("mean_C", "soft", "brown"))
                    or t - admitted[key] < g["min_contact_s"] + 2
                ):
                    active.add(pan)
                    # Bound the contact hot spot, not the cooler whole-pan mean.
                    cap = 174 if pan == "skillet" else 140
                    value = float(k.live.pans[pan].T.max())
                    if "stagger_s" in g and "cap" not in admitted:
                        cap = 143
                    heat(pan, float(np.clip((cap - value) / 12, 0.0, 1.0)))
        else:
            if not active and len(admitted) == len(targets):
                break
            for pan in slots.keys() - active:
                heat(pan, 0.0)
            tick()
    for pan in slots:
        heat(pan, 0.0)
    for _ in range(round((g["rest_s"] + 1.3) * hz)):
        tick()
    report()
    for key in targets:
        carry(k, key, "bowl", [-0.037 if key == "green" else 0.037, 0], tick)
    report()
    # A tilted cap can rock on its rim before falling flat. Leave it fully free.
    for _ in range(44):
        tick()
    return "bounded transport, measured burner drives and live pan to tissue heat"
