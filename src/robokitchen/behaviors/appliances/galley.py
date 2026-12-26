"""Reduced-order room physics. SI units except °C, grams and millilitres.

The caller supplies measured joint travel, current supports and elapsed time.
Coefficients are engineering estimates, not a food-safety prediction.
"""

import math
from dataclasses import dataclass


def approach(value, target, seconds, tau):
    return target + (value - target) * math.exp(-seconds / tau)


@dataclass
class Pot:
    capacity: float
    conductance: float
    water_g: float = 0
    base: float = 22.0
    handle: float = 22.0
    heat_J: float = 0.0
    watts: float = 0.0
    steam_g: float = 0.0
    escaped_g: float = 0.0

    def advance(self, dt, watts, lid, upright, food_J=0.0):
        self.watts = watts
        self.heat_J += dt * watts
        lost = min(self.water_g, max(0.0, 0.80 - upright) * dt * 320)
        self.water_g -= lost
        self.escaped_g += lost
        # Two metal nodes exchange equal and opposite heat. Liquid is
        # equilibrated with the vessel, with a latent heat plateau at boiling.
        link = self.conductance * (self.base - self.handle)
        self.handle += dt * (link - 0.45 * (self.handle - 22)) / (self.capacity * 0.12)
        cap = 0.88 * self.capacity + self.water_g * 4.18
        q = dt * (watts - link - (1.5 if lid else 2.5) * (self.base - 22)) - food_J
        self.base += q / cap
        evap = min(self.water_g, max(0.0, (self.base - 100) * cap) / 2257.0)
        self.base -= evap * 2257.0 / cap
        self.steam_g += evap
        self.water_g -= evap
        return evap


class Batch:
    """A two-node portion with continuous evaporation, softening and sear."""

    def __init__(self, profile):
        self.p = profile
        self.surface = self.core = 22.0
        self.water_g = profile["grams"] * profile["water"]
        self.soft = self.brown = self.char = self.seconds = 0.0
        self.received = 0.0

    def advance(self, dt, source, wet):
        q = self.p
        cap = q["grams"] * q["cp_J_gK"]
        link = q["internal_W_K"] * (self.surface - self.core)
        received = 0.0
        if source is not None:
            received = (
                (source - self.surface) * (1.25 if wet else 1.0) * q["contact_W_K"]
            )
            self.seconds += dt
        self.core += dt * link / (0.62 * cap)
        self.surface += (
            dt * (received - link - 0.042 * (self.surface - 22)) / (0.38 * cap)
        )
        self.received += dt * received
        vapor = (
            min(self.water_g, dt * max(0.0, self.surface - 85) * 0.00014)
            if not wet
            else 0.0
        )
        self.water_g -= vapor
        self.surface -= 2257 * vapor / (0.38 * cap)
        self.soft = approach(self.soft, 1.0, dt * max(0, self.core - 40), q["soft_Ks"])
        self.brown = approach(
            self.brown, 1.0, dt * max(0, self.surface - 103), q["brown_Ks"]
        )
        self.char = approach(self.char, 1.0, dt * max(0, self.surface - 162), 370.0)
        return received * dt


class Galley:
    """One state per actual room. No task name or score enters this solver."""

    def __init__(self, fn, interaction, masses, water=None, ingredient=None):
        self.fn = fn
        self.plan = interaction
        self.pots = {
            name: Pot(
                masses[name] * s["cp_J_kgK"],
                0.08 + 0.003 * s["conductivity_W_mK"],
                (water or {}).get(name, 0.0),
            )
            for name, s in fn["vessels"].items()
        }
        self.food = Batch(ingredient) if ingredient else None
        self.portions = {}
        self.air = []
        self.now = self.supplied = self.drained = self.volume = self.spill = 0.0
        self.smoke = self.captured = self.humidity_g = 0.0
        self.oven_C = self.rack_C = self.wash_C = 22.0
        self.wash_s = self.wash_ml = 0.0
        self.cold_C = 4.0
        self.ice_C = -18.0
        self.milk_C = 4.0
        self.goods = {}
        self.oven_J = 0.0
        self.water_flow = 0.0
        self.power = [0.0] * len(fn["dials"])

    def advance(
        self,
        dt,
        f,
        contacts,
        upright,
        lids,
        dish=None,
        drain=True,
        caught=None,
        stock_inside=None,
        supports=None,
    ):
        fn = self.fn
        self.now += dt

        def setting(key):
            return f.get(fn.get(key), 0.0)

        water = self.plan["water"]
        first = setting("tap") * water["rate_ml_s"]
        second = fn.get("second_tap", {})
        other = f.get(second.get("id"), 0.0) * second.get("rate_ml_s", 0.0)
        self.water_flow = first + other
        if self.water_flow:
            travel = math.sqrt(2 * (water["tip"][2] - water["floor_z"]) / 9.81)
            self.air.append((self.now + travel, first * dt, other * dt))
            self.supplied += dt * self.water_flow
        while self.air and self.air[0][0] <= self.now:
            _, v, w = self.air.pop(0)
            if caught in self.pots:
                pot = self.pots[caught]
                fill = min(v, max(0.0, 1200 - pot.water_g))
                cap = 0.88 * pot.capacity + 4.18 * pot.water_g
                pot.base = (cap * pot.base + 4.18 * fill * 18) / (cap + 4.18 * fill)
                v -= fill
                pot.water_g += fill
            self.volume += v + w
        out = min(self.volume, dt * 55 * math.sqrt(self.volume / 90)) if drain else 0.0
        self.drained += out
        self.volume -= out
        self.spill += max(0.0, self.volume - 9000)
        self.volume = min(self.volume, 9000.0)
        self.power = []
        transfer = {name: 0.0 for name in self.pots}
        for b, dial in zip(self.plan["burners"], fn["dials"], strict=True):
            level = f.get(dial, 0.0)
            vessel = contacts.get(dial)
            induction = fn["kind"] == "induction"
            watts = (
                b["watts"] * level
                if level > 0.025 and (not induction or vessel)
                else 0.0
            )
            self.power.append(watts)
            if vessel:
                transfer[vessel] += watts * (0.84 if induction else 0.48)
        joules = 0.0
        if self.food:
            pan = self.pots.get(dish)
            joules = self.food.advance(
                dt, pan.base if pan else None, bool(pan and pan.water_g)
            )
        loads = dict.fromkeys(self.pots, 0.0)
        if self.food and dish in loads:
            loads[dish] += joules
        for key, food in self.portions.items():
            name, normal = (supports or {}).get(key, (None, 1.0))
            if name is None:
                food.advance(dt)
            else:
                pot = self.pots[name]
                area = math.pi * (0.94 * fn["vessels"][name]["radius_m"]) ** 2
                wet = min(1.0, pot.water_g * 1e-6 / (area * food.p["height_m"]))
                loads[name] += food.advance(dt, pot.base, normal, wet)
            self.humidity_g += food.vapor_g_s * dt
        smoke = 0.0
        for name, pot in self.pots.items():
            self.humidity_g += pot.advance(
                dt,
                transfer[name],
                name in lids,
                upright[name],
                loads[name],
            )
            smoke += max(0, pot.base - 145) * 0.002
        extraction = setting("hood") * 0.64
        self.captured += self.smoke * dt * extraction
        self.smoke += dt * (smoke - self.smoke * (0.034 + extraction))
        self.humidity_g *= math.exp(-dt * (0.012 + extraction))
        if fn.get("oven"):
            opened = setting("oven")
            heating = setting("oven_dial") * 2900 if self.oven_C < 265 else 0.0
            radiant = (
                0.78
                * 5.67e-8
                * 0.28
                * ((self.oven_C + 273.15) ** 4 - (self.rack_C + 273.15) ** 4)
            )
            rack = 5 * (self.oven_C - self.rack_C) + radiant
            self.oven_C += (
                dt * (heating - (8.0 + 125 * opened) * (self.oven_C - 22) - rack) / 3100
            )
            self.rack_C += dt * rack / 640.0
            self.oven_J += dt * heating
        if fn.get("washer"):
            start = setting("washer_dial") > 0.25 and setting("washer") < 0.04
            if start:
                self.wash_s += dt
                self.wash_ml = min(3500, self.wash_ml + dt * 12)
            self.wash_C = approach(
                self.wash_C, 60 if start else 22, dt, 135 if start else 360
            )
        for group, attr, target in (
            ("cold", "cold_C", 4.0),
            ("freezer", "ice_C", -18.0),
        ):
            if not fn.get(group):
                continue
            air = getattr(self, attr)
            open_fraction = max(f.get(d, 0.0) for d in fn[group])
            # Warm air ingress competes with a thermostat and finite compressor.
            air = approach(air, 22, dt, 18 / max(0.0001, open_fraction))
            if open_fraction < 0.04:
                air = approach(air, target, dt, 56.0)
            setattr(self, attr, air)
        self.milk_C = approach(self.milk_C, self.cold_C, dt, 360.0)
        for key, inside in (stock_inside or {}).items():
            self.goods[key] = approach(
                self.goods.get(key, 4.0), self.cold_C if inside else 22.0, dt, 360.0
            )
