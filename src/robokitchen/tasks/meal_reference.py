"""Private thermal reference controller. Manipulation is prescribed, never inferred.

Units are s, g, °C, W, m. The same Pot and Portion solvers run in Station.
The one-room tissue backend is approximated here by this faster regression.
This is not a robot controller, recorder or success-rate benchmark.
"""

import json
import math
from functools import lru_cache

from robokitchen import data
from robokitchen.behaviors.appliances.galley import Pot
from robokitchen.behaviors.appliances.portions import Portion
from robokitchen.tasks.batch import items, score

HZ = 2
DT = 0.25


@lru_cache(None)
def material(kind):
    return json.loads(
        data.asset_path(f"assets/portions/{kind}/properties.json").read_bytes()
    )


class Rig:
    def __init__(self, spec, scale=1.0):
        self.spec = spec
        self.goal = g = spec["goal"]
        self.primary = g["pan"]
        self.method = g["method"]
        self.setup = {x["name"]: x for x in g["pans"]}
        self.pots = {
            k: Pot(
                p["capacity_J_K"],
                p["link_W_K"],
                spec.get("liquid_ml", 0) if k == g["pan"] else 0,
            )
            for k, p in self.setup.items()
        }
        self.fns = items(spec)
        self.ids = list(self.fns)
        self.portions = {
            k: Portion(material(v), 6 if self.method == "reheat" else 22)
            for k, v in self.fns.items()
        }
        self.where = {k: "prep" for k in self.ids}
        self.normals = dict.fromkeys(self.ids, 1.0)
        self.tilt = 0.0
        self.near = False
        self.rows = []
        self.events = []
        self.gain = scale
        self.initial_water = 0.0
        self.water_g = sum(p.water_g for p in self.pots.values())
        self.drained = 0.0
        self.plates = [0.0, 0.0]
        self.salt = 4.0 if self.method in ("reduce", "glaze") else 0.0
        self.pressed = 0.0
        self.collect()

    @property
    def t(self):
        return len(self.rows) / HZ

    @property
    def pot(self):
        return self.pots[self.primary]

    def record(self, verb, *args):
        self.events.append([self.t - 0.5, verb, *args])

    def collect(self):
        pans = {
            k: dict(
                C=p.base,
                W=p.watts,
                water=p.water_g,
                steam=p.steam_g,
                lost=p.escaped_g,
                tilt=self.tilt if k == self.primary else 0.0,
                near=self.near if k == self.primary else False,
            )
            for k, p in self.pots.items()
        }
        parts = {}
        for i, (k, p) in enumerate(self.portions.items()):
            # Ideal supports. XYZ only records fixture locations and plating offsets.
            site = self.where[k]
            center = self.goal["zones"].get(site, [0, 0, 0])
            if self.method == "nest":
                dx = (i % 6 - 2.5) * 0.043
                dy = 0.023 if i < 6 else -0.023
            else:
                dx = ((i % 4) - 1.5) * 0.05
                dy = (i // 4 - 1) * 0.05
            parts[k] = dict(
                kind=self.fns[k],
                site=site,
                xyz=[center[0] + dx, center[1] + dy, center[2] + p.p["height_m"] / 2],
                C=p.core,
                soft=p.soft,
                brown=p.brown,
                char=p.char,
                normal=self.normals[k],
                faces=p.sear.copy(),
            )
        self.rows.append(
            dict(
                parts=parts, pans=pans, off=not any(x.watts for x in self.pots.values())
            )
        )

    def run(self, seconds, targets=None, until=None):
        targets = targets or {}
        for _ in range(round(seconds * HZ)):
            if until and until():
                return
            for j in range(round(1 / (DT * HZ))):
                loads = dict.fromkeys(self.pots, 0.0)
                for k, f in self.portions.items():
                    site = self.where[k]
                    p = self.pots.get(site)
                    if p is None:
                        if site == "bath":
                            # A large cooling reservoir with an imposed boundary temperature.
                            f.advance(DT, 15.0, self.normals[k], 1.0)
                        else:
                            f.advance(DT)
                    else:
                        area = math.pi * (0.94 * self.setup[site]["radius_m"]) ** 2
                        wet = min(1, p.water_g * 1e-6 / (area * f.p["height_m"]))
                        loads[site] += f.advance(DT, p.base, self.normals[k], wet)
                for name, p in self.pots.items():
                    target = targets.get(name)
                    w = 0.0
                    if target is not None:
                        # Proportional controller with heat-loss and food-load compensation.
                        request = (
                            (target - p.base) * 95
                            + 2.5 * (p.base - 22)
                            + p.conductance * (p.base - p.handle)
                            + loads[name] / DT
                        )
                        w = min(
                            self.setup[name]["full_W"] * self.gain, max(0.0, request)
                        )
                    p.advance(
                        DT,
                        w,
                        False,
                        1.0 - (self.tilt if name == self.primary else 0),
                        loads[name],
                    )
            self.collect()
        if until and not until():
            raise RuntimeError(
                (
                    self.method,
                    "unreached endpoint",
                    self.t,
                    self.pot.base,
                    self.pot.water_g,
                )
            )

    def transfer(self, group, where):
        self.record("transfer", list(group), where)
        for k in group:
            self.where[k] = where

    def turn(self, group):
        self.record("turn", list(group))
        for k in group:
            self.normals[k] *= -1

    def heat(self, target, name=None):
        name = name or self.primary
        p = self.pots[name]
        self.record("preheat", name, target)
        self.run(
            480,
            {name: target},
            lambda: p.base >= min(100 if p.water_g else 200, target) - 1.0,
        )

    def pour(self, grams, name=None):
        name = name or self.primary
        p = self.pots[name]
        self.record("add_water_g", name, grams)
        cap = 0.88 * p.capacity + p.water_g * 4.18
        p.base = (p.base * cap + 18 * grams * 4.18) / (cap + grams * 4.18)
        p.water_g += grams
        self.water_g += grams

    def cook(self, variant):
        if variant == "noop":
            self.run(3)
            return
        g = self.goal
        m = self.method
        k = self.primary
        p = self.pot
        z = g["pans"][-1]["name"]
        ids = self.ids
        a, b = ids[: g["split"]], ids[g["split"] :]
        dest = g["service"]
        small = g["key"].startswith("03")

        def warm(group, T=145, t=30, pan=k):
            self.heat(T, pan)
            self.transfer(group, pan)
            self.run(t, {pan: T})
            self.turn(group)
            self.run(t, {pan: T})

        def batches(group):
            return (
                [group[i : i + 2] for i in range(0, len(group), 2)]
                if small
                else [group]
            )

        if m in ("return", "stagger", "nest", "alternate", "parallel"):
            if m == "parallel":
                self.heat(95, z)
                self.heat(146)
                self.transfer(a, k)
                self.transfer(b, z)
                self.run(37, {k: 146, z: 97})
                self.turn(a)
                self.run(37, {k: 146, z: 97})
            else:
                warm(a, 142, 30)
                reserve = m != "stagger"
                if variant == "counterfactual" and m in ("return", "stagger"):
                    reserve = not reserve
                if reserve:
                    self.transfer(a, "prep")
                    self.run(4, {k: 142})
                warm(b, 142, 22)
                if reserve and m != "alternate":
                    self.transfer(a, k)
                if g["key"] in ("01C1", "01C2"):
                    self.pour(16)
                self.run(14, {k: 130})
        elif m in (
            "poach",
            "recover",
            "split",
            "simmer",
            "chill",
            "low_chill",
            "drain",
            "coast",
            "skim",
            "soften",
            "wet_dry",
            "reduce",
            "glaze",
            "vent",
        ):
            if m == "drain":
                self.transfer(ids, k)
                self.heat(108)
            if m in ("poach", "recover", "split") or (
                m == "simmer" and variant == "counterfactual"
            ):
                if variant == "counterfactual":
                    self.heat(108)
                    self.run(8, {k: 108})
                    self.run(100, until=lambda: p.base < 96)
                for batch in batches(ids):
                    self.heat(91)
                    self.transfer(batch, k)
                    self.run(95, {k: 91})
                    if small:
                        self.run(1)
                        self.transfer(batch, "prep")
                        self.run(4)
            elif m in ("reduce", "glaze"):
                self.heat(95)
                self.transfer(ids, k)
                if m == "glaze":
                    self.run(400, {k: 110}, lambda: p.water_g < 34)
                    self.pour(24)
                self.run(480, {k: 110}, lambda: p.water_g <= 20)
            elif m == "vent":
                self.heat(94)
                self.transfer(ids, k)
                self.heat(145)
                self.run(240, {k: 145}, lambda: p.base >= 142)
                self.run(32, {k: 145})
            else:
                if m != "drain":
                    self.heat(108)
                    self.transfer(ids, k)
                if m == "coast":
                    self.run(108)
                else:
                    self.run(360, {k: 107}, lambda: p.steam_g > 6)
                    self.run(155 if m in ("soften", "drain") else 84, {k: 104})
                if m == "skim":
                    self.run(25)
                if m == "drain":
                    self.transfer(ids, "prep")
                    self.run(4)
                    self.record("drain", p.water_g)
                    self.drained += p.water_g
                    p.water_g = 0.0
                    self.transfer(ids, k)
                    self.run(12)
                elif m in ("chill", "low_chill"):
                    self.run(1)
                    self.transfer(ids, "bath")
                    self.run(140)
                    if m == "low_chill":
                        self.run(1)
                        self.transfer(ids, "low")
                        self.run(9)
                elif m == "wet_dry":
                    self.transfer(ids, "prep")
                    warm(ids, 147, 22, z)
                elif m == "soften":
                    # Estimated yield stress threshold at constant 8 N applied load.
                    self.pressed = sum(
                        8 >= 25 * (1 - f.soft) + 3 for f in self.portions.values()
                    )
            if m == "split":
                self.plates = [p.water_g * 0.4] * 2
                p.water_g -= sum(self.plates)
        elif m in (
            "waves",
            "rack",
            "dispatch",
            "reheat",
            "tip",
            "scoop",
            "sweat",
            "flip",
            "rotate",
        ):
            loads = (
                [a, b] if m in ("waves", "rack", "dispatch", "reheat") else batches(ids)
            )
            for i, group in enumerate(loads):
                if m == "sweat":
                    self.heat(105)
                    self.transfer(group, k)
                    self.run(35, {k: 105})
                    self.turn(group)
                    self.run(80, {k: 149})
                else:
                    warm(group, 148, 38 if m == "reheat" else 30)
                if m == "rotate":
                    self.turn(group)
                    self.run(12, {k: 145})
                self.run(2)
                if m == "tip":
                    self.tilt = 0.4
                    self.run(1)
                    self.tilt = 0
                self.transfer(
                    group,
                    (
                        "low"
                        if m == "rack"
                        else dest
                        if m in ("dispatch", "scoop", "tip")
                        else "prep"
                    ),
                )
                self.run(7)
                if m == "sweat" and i + 1 < len(loads):
                    self.run(240, until=lambda: p.base < 118)
        elif m in ("braise", "dry_wet", "deglaze"):
            warm(ids, 148, 30)
            if m == "deglaze":
                self.run(1)
                self.transfer(ids, "low")
                self.pour(41)
                self.run(300, {k: 110}, lambda: p.water_g <= 12)
            elif m == "braise":
                self.pour(82)
                self.run(120, {k: 104})
            else:
                self.pour(160, z)
                self.transfer(ids, z)
                self.run(180, {z: 104})
        elif m in ("crust", "baste"):
            self.heat(149)
            self.transfer(ids, k)
            self.run(72, {k: 149})
            if m == "baste":
                self.tilt = 0.11
                self.run(9, {k: 127})
                self.tilt = 0.0
            else:
                self.turn(ids)
                self.run(3, {k: 125})
        else:
            warm(ids, 157 if m == "flash" else 148, 30)
            if m in ("dress", "rest", "low_hot"):
                self.run(1)
                self.transfer(ids, "low" if m == "low_hot" else "prep")
                self.run(17)
            if m == "hold":
                self.run(12)
            if m in ("carry_pan", "carry_plate"):
                self.run(2)
                loaded = m == "carry_pan"
                if variant == "counterfactual":
                    loaded = not loaded
                if loaded:
                    self.run(6)
                    self.near = True
                    self.run(2)
                    self.tilt = 0.4
                    self.run(1)
                else:
                    self.transfer(ids, "serve")
                    self.run(8)
        self.record("cut_power")
        self.run(1)
        if variant == "delayed":
            self.record("delay_before_delivery")
            self.transfer(ids, "prep")
            self.run(g["max_service_s"] + 5)
        self.transfer(ids, dest)
        self.tilt = 0.0
        self.run(2)
        if variant == "near_miss":
            self.transfer(ids[-1:], "prep")
            self.run(2)
        residual = self.water_g - (
            sum(x.water_g + x.escaped_g + x.steam_g for x in self.pots.values())
            + self.drained
            + sum(self.plates)
        )
        assert abs(residual) < 1e-6, (m, residual)


def simulate(spec, variant="reference", scale=1.0):
    rig = Rig(spec, scale)
    rig.cook(variant)
    result = score(spec, rig.rows, sample_hz=HZ)
    result.update(
        events=rig.events,
        elapsed_s=(len(rig.rows) - 1) / HZ,
        concentration=rig.salt / (rig.pot.water_g + rig.salt) if rig.salt else 0,
        yield_count=rig.pressed,
        broth_delivered_g=rig.plates,
    )
    return result, rig.rows


if __name__ == "__main__":
    import sys

    from robokitchen.tasks import catalog

    for key, spec in catalog().items():
        if (
            spec.get("goal", {}).get("type") != "batch"
            or sys.argv[1:]
            and key not in sys.argv[1:]
        ):
            continue
        try:
            res, rows = simulate(spec)
            print(
                key,
                spec["goal"]["method"],
                res["elapsed_s"],
                [k for k, v in res["checks"].items() if not v],
                {
                    k: round(v, 2)
                    for k, v in list(res.get("diagnostics", {}).items())[2:]
                },
                flush=True,
            )
        except Exception as exc:
            print("ERROR", key, repr(exc), flush=True)
