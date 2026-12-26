"""CPU reference trajectories for 30 supporting tasks in the private ten-room suite.

Tool-centre paths are prescribed. They are *not* robot policy rollouts. Galley models
real room appliances. Auxiliary supports and payloads are explicitly approximated.
All scores are recomputed from observations; the controller and label are not inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

from robokitchen.behaviors.appliances.galley import Galley

DT = 0.1  # CPU samples, independent of the public 20 Hz robot controller
HOLD = 10
from robokitchen import data as runtime_data

ROOT = Path(__file__).resolve().parent
# ID | displayed objective | human-readable procedure (no evaluator reads this text)
_DESIGN = """\
01P|Bisect the zucchini near its center, separate the pieces by size and park the knife.|Center the slice;Brace it on the board;Cut through;Return the knife;Place the larger piece in the steel bowl;Put the smaller in the second dish
01M|Stop the running tap, unblock the drain and recover the mushroom from the basin before wasting 1.5 L.|Close the tap;Open the drain;Lift the mushroom from the sink;Release it into the steel bowl
01E|Move the left zucchini to its mirror position without displacing the mushroom.|Lift the slice;Clear the mushroom;Lower and release on the opposite side
02P|Match the two steamer lids and give each pot a 3 mm layer of water.|Identify both diameters;Measure a portion for the left pot;Pour into it;Measure the larger portion;Fill the right pot;Seat the matching lids
02M|Twice rinse the measuring cup and drain it over the sink without spilling.|Catch a first fill;Tip out the rinse;Refill;Invert to drain;Leave the tap off
02E|Move the raw carrot from the prep side into the serving dish.|Grip near the center;Lift clear of the counter;Lower flat and release
03P|Wash the first pan, drain it, return it to the induction zone and test the coupling.|Carry the cold pan to the island sink;Rinse its interior;Drain it;Center it on the original zone;Verify heating;Turn off the zone
03M|Load the rice bowl on the lower rack and start a closed-door wash.|Open the washer;Pull out the rack;Seat the bowl;Return the rack;Close the door;Start the wash
03E|Transfer the raw squash slice to the pass without letting it roll off.|Lift the slice;Move over the serving dish;Release it flat
04P|Take the first chilled carton, measure 60 g, reseal and return the remainder to its shelf.|Open the refrigerator;Take the marked carton;Close the door;Dispense over the scale;Reseal the carton;Return it to its original compartment;Close the door
04M|Scrape the dirty plate into the waste cup before loading it on the lower rack.|Sweep the plate with the turner;Collect the scraps;Open the washer and pull the rack;Seat the plate;Slide the rack home;Close the door
04E|Place the pepper in the marked service area and keep it inside the boundary.|Lift the pepper;Move it to the pass;Release without rolling
05P|Take chilled produce, cut a portion in two on the board, sort the pieces into dishes and return the resealed pack.|Remove the pack;Close the door;Portion onto the board;Reseal the pack;Brace and cut;Park the knife;Separate the portions;Return the remainder
05M|Load the small bowl above the large bowl, leave the delicate bowl out and start the dishwasher.|Select the two washable bowls;Open the washer;Extend the racks;Place each bowl at its assigned height;Stow and close;Start the wash
05E|Transfer the raw eggplant slice into the serving dish without bridging its rim.|Support the whole slice;Lift clear;Release inside the rim
06P|Weigh two portions of 45 g and 75 g, deliver them together to the rear pass and return the turner to the stove.|Weigh into the smaller bowl;Top up the larger bowl;Load both on the tray;Carry across the aisle;Set down at the rear pass;Stage the turner
06M|Start the higher-capacity pot first and bring it to 80 C alongside the second pan at 52 C with both burners off.|Check residual heat;Start the higher-capacity vessel;Start the second burner later;Shut them off independently;Let both stabilize
06E|Put the used turner on the heatproof rest so the hot end clears the wood.|Lift by the handle;Align the working end;Release on the rest
07P|Rinse the produce under the island tap, drain, cut and divide between two dishes.|Collect at the prep site;Rinse until clean;Let water drain;Brace on the board;Slice in two;Return the knife;Sort by size
07M|Restore power to the displaced induction pan, verify heating and leave the zone off.|Check power with the dial on;Disable the zone;Recenter the pan;Heat briefly;Turn it off
07E|Close the chiller, withdraw and check for rebound.|Push the door shut;Release;Withdraw the hand
08P|Wash dirty produce at the window sink, finish at the clean island sink, drain in batches, then cut and box it.|Sort the two portions;Rinse soil at the window;Move to the island sink;Rinse each clean;Drain both;Park the second portion by the dish;Cut the first portion;Return the knife;Pack the pieces
08M|Measure and carry 100 mL of water from the island to the first pot without spilling.|Catch the measured volume;Close the tap;Carry the cup across the aisle;Pour into the pot;Drain the cup
08E|Stop the stronger island stream, turn off the window trickle and leave both basins drained using less than 150 mL.|Locate the stronger stream;Shut the island tap;Shut the window tap;Withdraw;Check drainage
09P|At the low table, weigh 40 g and 80 g separately, seal the boxes and deliver to the high counter.|Read the quantities;Weigh the first portion;Top up the second box;Seal both;Raise each box from the low table;Set both down at the high pass
09M|Inspect the empty oven, close it and preheat both the air and the rack before switching off.|Open for inspection;Close the door;Apply high heat;Reduce power as the air warms;Wait for the rack;Switch off
09E|Return the long serving spoon to its rest without leaving its head over the edge.|Pick up by the handle;Center the spoon head;Set down and let it settle
10P|Take chilled produce, close the refrigerator, rinse and drain it at the side sink, then verify a 60 g serving on the scale and deliver around the corner.|Retrieve the cold pack;Seal the refrigerator;Move to the side sink;Wash and drain;Weigh a portion;Deliver to the opposite pass
10M|Vent the warm oven and restore the air and rack temperatures without overshooting.|Read the initial temperatures;Vent the cavity;Close the door;Restore heat;Cut power early;Let the rack settle
10E|Shut the refrigerator and clear the approach aisle.|Push the door shut;Release the handle;Back the base away from the door
"""


def catalog():
    result = {}
    for line in _DESIGN.splitlines():
        key, instruction, recipe = line.split("|")
        steps = recipe.split(";")
        result[key] = {
            "instruction": instruction,
            "recipe": ". ".join(steps) + ".",
            "steps": steps,
            "scene": f"scenes/kitchen_{key[:2]}/scene.usda",
            "category": {"P": "preparation", "M": "maintenance", "E": "elementary"}[
                key[2]
            ],
            "sample_hz": round(1 / DT),
            "simple": key.endswith("E") or key in ("01M", "02M", "03M", "04M", "05M"),
        }
    return result


@lru_cache(maxsize=16)
def _load(directory, n):
    entry = json.loads((ROOT / "service_anchors.json").read_bytes())[n]
    folder = Path(directory) / "scenes" / ("kitchen_" + n)
    for name, digest in entry["sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Re-extract CPU anchors for changed {folder / name}")
    bodies = entry["bodies"]
    if n == "01":
        # Support heights from Kitchen 01's board, basin floor and bowl bottom.
        fn = {
            "stations": {
                "prep": offset(bodies["board"]["xyz"], z=0.032),
                "serve": offset(bodies["bowl"]["xyz"], z=0.008),
            },
            "vessels": {},
        }
        plan = {
            "water": {
                "tip": bodies["water"]["xyz"],
                "rate_ml_s": 105,
                "floor_z": 0.729,
            },
            "burners": [],
        }
    else:
        fn, plan = (
            json.loads((folder / f).read_bytes())
            for f in ("function.json", "interaction.json")
        )
    return fn, plan, bodies


def offset(p, x=0.0, y=0.0, z=0.0):
    return (p[0] + x, p[1] + y, p[2] + z)


def _at(row, name, target, radius=0.024):
    return math.dist(row["xyz_m"][name], target) < radius


def _ordered(rows, *conditions):
    it = iter(rows)
    return all(any(test(row) for row in it) for test in conditions)


def _held(rows, cond):
    return len(rows) >= HOLD and all(cond(r) for r in rows[-HOLD:])


def _settled(rows, name, dst, tol=0.024):
    return _held(
        rows,
        lambda r: (
            r["held"] != name
            and _at(r, name, dst, tol)
            and _at(r, name, rows[-1]["xyz_m"][name], 0.004)
        ),
    )


def _lift(rows, name, dz=0.065):
    return max(r["xyz_m"][name][2] for r in rows) >= rows[0]["xyz_m"][name][2] + dz


class Bench:
    """Prescribed grasps and support locations. Only numeric state is scored."""

    def __init__(self, key, variant):
        self.key = key
        self.n = key[:2]
        self.miss = variant == "near_miss"
        self.idle = variant == "noop"
        directory = str(runtime_data.root())
        fn, plan, bodies = _load(directory, self.n)
        self.fn, self.plan, self.bodies = fn, plan, bodies
        self.points = {k: tuple(p) for k, p in fn["stations"].items()}
        self.prep, self.serve = self.points["prep"], self.points["serve"]
        self.tap = offset(plan["water"]["tip"], z=-0.12)
        self.flow = plan["water"]["rate_ml_s"]
        self.xy = {}
        self.s = {"held": None}
        self.rows = []
        self.controls = {}
        self.plant = (
            Galley(fn, plan, {k: bodies[k]["kg"] for k in fn["vessels"]})
            if self.n != "01"
            else None
        )
        self.contacts = {}
        self.pans = {}
        self.lids = set()
        self.on_tick = None

    def body(self, name):
        return tuple(self.bodies[name]["xyz"])

    def observe(self):
        self.rows.append(
            {
                "time_s": round(len(self.rows) * DT, 5),
                "xyz_m": {k: list(p) for k, p in self.xy.items()},
                **self.s,
            }
        )

    def tick(self, count=1):
        for _ in range(count):
            if self.on_tick:
                self.on_tick()
            if self.plant:
                g = self.plant
                g.advance(
                    DT,
                    self.controls,
                    self.contacts,
                    {p: 1.0 for p in g.pots},
                    self.lids,
                )
                if self.fn.get("cold"):
                    self.s["cold_C"] = g.cold_C
                if self.pans:
                    for label, name in self.pans.items():
                        pot = g.pots[name]
                        self.s[label + "_C"] = pot.base
                        self.s[label + "_W"] = pot.watts
                        self.s[label + "_J"] = pot.heat_J
                if self.key in ("09M", "10M"):
                    self.s.update(air_C=g.oven_C, rack_C=g.rack_C, heat_J=g.oven_J)
                if self.key in ("03M", "05M"):
                    self.s.update(wash_s=g.wash_s, wash_C=g.wash_C, wash_ml=g.wash_ml)
            self.observe()

    def start(self):
        self.tick()
        if self.idle:
            self.tick(20)
        return not self.idle

    def wait(self, condition, limit=1800):
        for _ in range(limit):
            if condition():
                return
            self.tick()
        raise RuntimeError("Control timeout: " + self.key)

    def ramp(self, field, value, ticks=6, device=None, update=None):
        a = self.s[field]
        for i in range(1, ticks + 1):
            self.s[field] = value if i == ticks else a + (value - a) * i / ticks
            if device:
                self.controls[device] = self.s[field]
            if update:
                update()
            self.tick()

    def move(self, name, dst, speed=0.55, update=None):
        p = self.xy[name]
        count = max(2, math.ceil(math.dist(p, dst) / (speed * DT)))
        for i in range(1, count + 1):
            u = i / count
            self.xy[name] = tuple(x + (y - x) * u for x, y in zip(p, dst))
            if update:
                update()
            self.tick()

    def carry(self, name, dst, lift=0.137, update=None, release=True):
        # Translate above both supports. Release is separate from motion.
        self.s["held"] = name
        p = self.xy[name]
        z = max(p[2], dst[2]) + lift
        for q in [(*p[:2], z), (*dst[:2], z), dst]:
            self.move(name, q, update=update)
        if release:
            self.s["held"] = None
        self.tick(2)


# Transfers and closure -------------------------------------------------------
_FOOD = {
    "01": "zucchini",
    "02": "carrot",
    "03": "squash",
    "04": "pepper",
    "05": "eggplant",
}


def _transfer_layout(b):
    if b.n == "01":
        return (
            "zucchini",
            offset(b.prep, -0.127, -0.068),
            offset(b.prep, 0.127, -0.068),
            0.022,
        )
    if b.n in _FOOD:
        return _FOOD[b.n], b.prep, b.serve, 0.030
    tool = "Turner" if b.n == "06" else "ServingSpoon"
    # The working end is offset from the asset origin on a projected rest.
    return tool, b.body(tool), offset(b.prep, y=0.080, z=0.014), 0.023


def _transfer(b):
    item, src, dst, tol = _transfer_layout(b)
    b.xy[item] = src
    if b.n == "01":
        b.xy["guard"] = offset(b.prep, y=-0.068)
    b.s.update(speed_m_s=0.0, tilt_rad=0.0)
    if not b.start():
        return
    if b.n == "01":

        def contact():
            p = b.xy["guard"]
            if math.dist(p, b.xy[item]) < 0.045:
                b.xy["guard"] = offset(p, y=0.014)

        b.carry(item, dst, 0.024 if b.miss else 0.10, contact)
    else:
        # A lateral release gives the payload momentum. Friction dissipates it.
        b.carry(item, dst)
        b.s["speed_m_s"] = 0.24 if b.miss else 0.015
        for _ in range(9):
            speed = b.s["speed_m_s"]
            b.xy[item] = offset(b.xy[item], x=speed * DT)
            b.s["speed_m_s"] = max(0.0, speed - 0.55 * DT)
            b.s["tilt_rad"] = max(0.0, math.dist(b.xy[item], dst) - tol) * 10
            b.tick()


def _transfer_score(b, rows):
    item, src, dst, tol = _transfer_layout(b)
    c = {
        "origin": _at(rows[0], item, src),
        "lifted": _lift(rows, item, 0.045 if b.n == "01" else 0.08),
        "landed": _settled(rows, item, dst, tol),
        "stopped": _held(
            rows, lambda r: r["speed_m_s"] < 0.005 and r["tilt_rad"] < 0.15
        ),
    }
    if b.n == "01":
        c["guard"] = all(_at(r, "guard", offset(b.prep, y=-0.068), 0.01) for r in rows)
    return c


def _closure(b):
    door = b.fn["cold"][0]
    home = b.fn["parking"]["cold"]
    hinge = b.body(door)
    start = offset(home, z=-home[2])
    b.xy.update(base=start, hand=hinge)
    b.s["aperture"] = 0.65
    b.controls[door] = 0.65
    if not b.start():
        return
    b.s["held"] = door
    b.ramp("aperture", 0.0, 12, door)
    b.s["held"] = None
    if b.miss and b.n == "07":
        b.ramp("aperture", 0.09, 4, door)
    b.move("hand", offset(hinge, x=-0.21, z=-0.1))
    if b.n == "10" and not b.miss:
        b.move("base", offset(start, x=-0.58), 0.35)


def _closure_score(b, rows):
    hinge = b.body(b.fn["cold"][0])
    c = {
        "start_open": rows[0]["aperture"] > 0.5,
        "sealed": _held(rows, lambda r: r["aperture"] < 0.04),
        "withdrawn": _held(
            rows,
            lambda r: math.dist(r["xyz_m"]["hand"], hinge) > 0.16 and not r["held"],
        ),
    }
    if b.n == "10":
        c["aisle"] = _held(
            rows,
            lambda r: math.dist(r["xyz_m"]["base"], rows[0]["xyz_m"]["base"]) > 0.45,
        )
    return c


# Water balance --------------------------------------------------------------
def _targets(b):
    return [
        math.pi * v["radius_m"] ** 2 * 0.003 * 1e6 for v in b.fn["vessels"].values()
    ]


def _water(b):
    s = b.s
    rescue = b.key == "01M"
    stop = b.key == "08E"
    fill = b.key == "02P"
    wash = b.key == "02M"
    s.update(
        tap=0.65 if rescue or stop else 0.0,
        drain=0.0 if rescue else 1.0,
        tilt_rad=0.0,
        cup_ml=0.0,
        basin_ml=190.0 if rescue or stop else 0.0,
        waste_ml=0.0,
        supply_ml=0.0,
        spill_ml=0.0,
        left_ml=0.0,
        right_ml=0.0,
        residue_mg=50.0,
    )
    if rescue or stop:
        b.xy["hand"] = b.tap
    ports = [offset(q["center"], z=0.176) for q in b.plan["burners"][:2]]
    if stop:
        s.update(window_tap=0.18, window_basin_ml=60.0)
    if rescue:
        b.xy["mushroom"] = (0.748, 0.241, 0.739)
    elif not stop:
        b.xy["cup"] = b.tap
    if fill:
        for i in range(2):
            b.xy["Lid" + str(i)] = b.points["lid" + str(i)]

    def step():
        v = s["tap"] * b.flow * DT
        s["supply_ml"] += v
        if stop:
            other = b.fn["second_tap"]["rate_ml_s"] * s["window_tap"] * DT
            s["supply_ml"] += other
            level = s["window_basin_ml"] + other
            out = min(level, DT * 55 * math.sqrt(level / 90))
            s["window_basin_ml"] = level - out
            s["waste_ml"] += out
        if "cup" in b.xy and math.dist(b.xy["cup"], b.tap) < 0.045:
            s["cup_ml"] += v
            s["spill_ml"] += max(0.0, s["cup_ml"] - 180.0)
            s["cup_ml"] = min(180.0, s["cup_ml"])
        else:
            s["basin_ml"] += v
        if s["tilt_rad"] > 0.5 and s["cup_ml"] > 0:
            q = min(s["cup_ml"], DT * 110 * math.sin(s["tilt_rad"] - 0.5))
            s["residue_mg"] *= 1 - q / (s["cup_ml"] + 8)
            s["cup_ml"] -= q
            p = b.xy["cup"]
            if math.dist(p, b.tap) < 0.09:
                s["basin_ml"] += q
            elif math.dist(p, ports[0]) < 0.045:
                s["left_ml"] += q
            elif len(ports) > 1 and math.dist(p, ports[1]) < 0.045:
                s["right_ml"] += q
            else:
                s["spill_ml"] += q
        out = min(s["basin_ml"], DT * 55 * math.sqrt(s["basin_ml"] / 90) * s["drain"])
        s["waste_ml"] += out
        s["basin_ml"] -= out

    b.on_tick = step
    if not b.start():
        return

    def dose(ml):
        while ml - s["cup_ml"] > 1.0e-7:
            s["tap"] = min(0.85, (ml - s["cup_ml"]) / DT / b.flow)
            b.tick()
        s["tap"] = 0.0
        b.tick(2)

    def tip():
        b.ramp("tilt_rad", 1.95)
        b.wait(lambda: s["cup_ml"] < 0.01)
        b.ramp("tilt_rad", 0.0)

    if rescue or stop:
        if not stop or not b.miss:
            b.ramp("tap", 0.0)
        if stop:
            second = offset(b.fn["second_tap"]["tip"], z=-0.12)
            b.move("hand", second)
            b.ramp("window_tap", 0.0)
            b.move("hand", offset(second, y=-0.18))
        else:
            b.move("hand", offset(b.tap, y=-0.18))
        if rescue:
            b.ramp("drain", 1.0)
            if not b.miss:
                b.carry("mushroom", b.serve)
        b.tick(65)
    elif wash:
        b.s["held"] = "cup"
        dose(90)
        tip()
        if not b.miss:
            dose(80)
            tip()
        b.s["held"] = None
        b.tick(55)
    else:
        amounts = _targets(b) if fill else [100.0]
        if fill and b.miss:
            amounts.reverse()
        for i, amount in enumerate(amounts):
            s["held"] = "cup"
            dose(amount)
            b.move("cup", offset(b.tap, z=0.13))
            if not fill and b.miss:
                b.ramp("tilt_rad", 1.1, 3)
                b.ramp("tilt_rad", 0.0, 3)
                # Top up after a spill. The final net volume alone now looks correct.
                b.move("cup", b.tap)
                dose(amount)
                b.move("cup", offset(b.tap, z=0.13))
            b.move("cup", ports[i])
            tip()
            b.move("cup", b.tap)
            s["held"] = None
            b.tick()
        if fill:
            for i in range(2):
                b.carry("Lid" + str(i), b.body("Lid" + str(i)))


def _water_score(b, rows):
    a, e = rows[0], rows[-1]

    def mass(r):
        return r.get("window_basin_ml", 0.0) + sum(
            r[x + "_ml"] for x in ("basin", "waste", "spill", "left", "right", "cup")
        )

    c = {
        "balance": all(
            abs(mass(r) - r["supply_ml"] - mass(a) + a["supply_ml"]) < 1.0e-4
            for r in rows
        ),
        "shut": _held(rows, lambda r: r["tap"] < 0.002),
        "dry": e["spill_ml"] < 0.5,
    }
    if b.key == "01M":
        c.update(
            recovered=_settled(rows, "mushroom", b.serve) and _lift(rows, "mushroom"),
            cleared=e["basin_ml"] < 40 and e["drain"] > 0.98 and e["supply_ml"] < 1500,
            order=_ordered(
                rows,
                lambda r: r["tap"] < 0.01 and r["drain"] == 0,
                lambda r: r["drain"] > 0.95 and not r["held"],
                lambda r: r["xyz_m"]["mushroom"][2] > 0.94,
            ),
        )
    elif b.key == "08E":
        second = offset(b.fn["second_tap"]["tip"], z=-0.12)
        c.update(
            running=a["tap"] > 0.5 and a["window_tap"] > 0,
            drained=e["basin_ml"] < 5
            and e["window_basin_ml"] < 5
            and e["supply_ml"] < 150,
            first=_ordered(
                rows,
                lambda r: r["tap"] < 0.002 and r["window_tap"] > 0.15,
                lambda r: r["window_tap"] < 0.002,
            ),
            window=_held(rows, lambda r: r["window_tap"] < 0.002),
            withdrawn=_held(
                rows,
                lambda r: (
                    not _at(r, "hand", b.tap, 0.13) and not _at(r, "hand", second, 0.13)
                ),
            ),
        )
    elif b.key == "02M":
        c.update(
            twice=_ordered(
                rows,
                lambda r: r["cup_ml"] > 65,
                lambda r: r["cup_ml"] < 1,
                lambda r: r["cup_ml"] > 65,
                lambda r: r["cup_ml"] < 1,
            ),
            residue=e["residue_mg"] < 1,
            drained=e["basin_ml"] < 10 and e["cup_ml"] < 1,
        )
    elif b.key == "02P":
        left, right = _targets(b)
        c.update(
            left=abs(e["left_ml"] - left) < 2,
            right=abs(e["right_ml"] - right) < 2,
            total=abs(e["supply_ml"] - left - right) < 2,
            dosing_order=_ordered(
                rows,
                lambda r: r["cup_ml"] > 60 and not r["tap"],
                lambda r: r["left_ml"] > 60 and r["right_ml"] == 0 and r["cup_ml"] < 1,
                lambda r: r["cup_ml"] > 60 and not r["tap"],
                lambda r: r["right_ml"] > 60 and r["cup_ml"] < 1,
                lambda r: r["held"] in ("Lid0", "Lid1"),
            ),
        )
        for name in ("Lid0", "Lid1"):
            c[name] = _lift(rows, name) and _settled(rows, name, b.body(name), 0.012)
    else:
        c.update(
            dose=abs(e["left_ml"] - 100) < 2,
            held=_ordered(
                rows,
                lambda r: r["cup_ml"] > 98 and not r["tap"],
                lambda r: r["left_ml"] > 1 and not r["tap"],
            ),
            empty=e["cup_ml"] < 1,
        )
    return c


# Induction, gas and oven heat use the same Galley model as the room verifier.
def _hob(b):
    s = b.s
    double = b.key == "06M"
    wash = b.key == "03P"
    count = 2 if double else 1
    zones = b.plan["burners"][:count]
    names = [z["vessel"].split("/")[-1] for z in zones]
    labels = ["a", "b"][:count]
    b.pans = dict(zip(labels, names))
    dials = b.fn["dials"][:count]
    for label, name in b.pans.items():
        b.xy[name] = b.body(name)
        s[label + "_level"] = 0.0
    s.update(film_ml=0.0, soil_mg=20.0, flow_ml_s=0.0, tilt_rad=0.0, rinse_ml=0.0)
    if b.key == "07M":
        b.xy[names[0]] = offset(b.xy[names[0]], x=0.122)
        s["a_level"] = 0.85
    if double:
        b.plant.pots[names[0]].base = 30.0
        b.plant.pots[names[1]].base = 24.0

    def step():
        b.contacts.clear()
        for i, (label, name) in enumerate(b.pans.items()):
            p = b.xy[name]
            center = zones[i]["center"]
            s[label + "_ecc_m"] = math.dist(p[:2], center[:2])
            if s[label + "_ecc_m"] < 0.095 and abs(p[2] - center[2]) < 0.014:
                b.contacts[dials[i]] = name
            b.controls[dials[i]] = s[label + "_level"]
        if wash:
            flow = s["flow_ml_s"] if math.dist(b.xy[names[0]], b.tap) < 0.03 else 0.0
            s["rinse_ml"] += flow * DT
            s["soil_mg"] *= math.exp(-flow * DT / 40)
            discarded = max(0.0, math.sin(s["tilt_rad"] - 0.4)) * 120 * DT
            s["film_ml"] = max(0.0, s["film_ml"] + flow * DT - discarded)

    b.on_tick = step
    if not b.start():
        return
    if double:
        # Start the larger heat capacity first. The shutdowns are independent.
        b.ramp("b_level", 0.9)
        b.wait(lambda: s["b_C"] >= 61.0)
        b.ramp("a_level", 0.85)
        b.wait(lambda: s["a_C"] >= 51.0)
        b.ramp("a_level", 0.0)
        b.wait(lambda: s["b_C"] >= 94.0 if b.miss else s["b_C"] >= 79.0)
        b.ramp("b_level", 0.0)
    else:
        name = names[0]
        if wash:
            b.carry(name, b.tap, release=False)
            b.ramp("flow_ml_s", b.flow * 0.7)
            b.wait(lambda: s["soil_mg"] < 0.6)
            b.ramp("flow_ml_s", 0.0)
            b.ramp("tilt_rad", 1.85)
            b.wait(lambda: s["film_ml"] < 1)
            b.ramp("tilt_rad", 0.0)
        else:
            b.tick(10)
            b.ramp("a_level", 0.0)
        b.carry(name, offset(b.body(name), x=0.116 if b.miss else 0.0))
        b.ramp("a_level", 0.76)
        b.tick(35)
        b.ramp("a_level", 0.0)


def _hob_score(b, rows):
    a, e = rows[0], rows[-1]
    if b.key == "06M":
        return {
            "stagger": _ordered(
                rows,
                lambda r: r["b_W"] > 100 and r["a_W"] == 0,
                lambda r: r["b_W"] > 100 and r["a_W"] > 100,
                lambda r: r["b_W"] > 100 and r["a_W"] == 0,
            ),
            "both_heated": e["a_J"] > 1000 and e["b_J"] > 1000,
            "simultaneous": _held(
                rows, lambda r: 48 <= r["a_C"] <= 56 and 76 <= r["b_C"] <= 84
            ),
            "off": _held(rows, lambda r: r["a_level"] == r["b_level"] == 0),
        }
    name = b.plan["burners"][0]["vessel"].split("/")[-1]
    c = {
        "reseated": _settled(rows, name, b.body(name), 0.02),
        "coupled": sum(r["a_W"] > 200 and r["a_ecc_m"] < 0.02 for r in rows) >= 30,
        "heated": e["a_C"] > a["a_C"] + 4 and e["a_J"] > 1000,
        "off": _held(rows, lambda r: r["a_level"] < 0.01 and r["a_W"] == 0),
    }
    if b.key == "03P":
        c.update(
            washed=e["rinse_ml"] > 100 and e["soil_mg"] < 1,
            dry=e["film_ml"] < 1,
            sequence=_ordered(
                rows,
                lambda r: _at(r, name, b.tap) and r["film_ml"] > 100,
                lambda r: r["tilt_rad"] > 1 and r["film_ml"] < 1,
                lambda r: r["a_W"] > 100,
            ),
        )
    else:
        c["diagnosis"] = _ordered(
            rows,
            lambda r: r["a_level"] > 0.5 and r["a_W"] == 0,
            lambda r: r["a_level"] < 0.01 and r["a_ecc_m"] > 0.1,
            lambda r: r["a_ecc_m"] < 0.02 and r["a_W"] > 0,
        )
    return c


def _oven(b):
    hot = b.key == "10M"
    if hot:
        b.plant.oven_C, b.plant.rack_C = 130.0, 108.0
    s = b.s
    s.update(power=0.0, door=0.0)
    if not b.start():
        return
    b.ramp("door", 1.0, 8, b.fn["oven"])
    if hot:
        b.wait(lambda: s["air_C"] < 101.0)
    else:
        b.tick(20)
    b.ramp("door", 0.0, 8, b.fn["oven"])
    b.ramp("power", 1.0, 5, b.fn["oven_dial"])
    if hot:
        b.wait(lambda: s["air_C"] >= (124.0 if b.miss else 114.0))
    else:
        b.wait(lambda: s["air_C"] >= 76.0)
        b.ramp("power", 0.38, 5, b.fn["oven_dial"])
        if not b.miss:
            b.wait(lambda: s["rack_C"] >= 54.0)
    b.ramp("power", 0.0, 5, b.fn["oven_dial"])
    b.tick(40)


def _oven_score(b, rows):
    hot = b.key == "10M"
    air, rack = (113, 109) if hot else (79, 55)
    c = {
        "inspected": _ordered(
            rows,
            lambda r: r["door"] > 0.9 and r["power"] == 0,
            lambda r: r["door"] < 0.01 and r["power"] > 0.8,
        ),
        "interlock": all(r["power"] < 0.01 or r["door"] < 0.04 for r in rows),
        "simultaneous": _held(
            rows, lambda r: abs(r["air_C"] - air) < 5 and abs(r["rack_C"] - rack) < 4
        ),
        "shut": _held(rows, lambda r: r["power"] == 0 and r["door"] == 0),
        "input": rows[-1]["heat_J"] > 5000.0,
    }
    if hot:
        c["vented"] = rows[0]["air_C"] > 125 and min(r["air_C"] for r in rows) < 103
        c["overshoot"] = (
            max((r["air_C"] for r in rows if r["heat_J"] > 0), default=130.0) < 119.0
        )
    else:
        c["reduced"] = sum(0.3 <= r["power"] <= 0.45 for r in rows) >= 30
    return c


# Dish handling. Slots are added CPU supports relative to each washer hinge.
def _slots(b, rack):
    door = b.body(b.fn["washer"])
    nx, ny = (
        -math.cos(b.fn["parking"]["washer"][2]),
        -math.sin(b.fn["parking"]["washer"][2]),
    )
    reach = -0.18 + 0.42 * rack
    pos = offset(door, nx * reach, ny * reach, 0.155)
    return [pos, offset(pos, z=0.235)]


def _ware(b):
    return {"03": ("RiceBowl",), "04": ("Plate00",), "05": ("bowl2", "bowl0")}[b.n]


def _washer(b):
    s = b.s
    ware = _ware(b)
    clean = b.n == "04"
    for name in ware:
        b.xy[name] = b.prep if clean else b.body(name)
    if b.n == "05":
        b.xy["bowl1"] = b.body("bowl1")
    if clean:
        b.xy["Turner"] = b.body("Turner")
    s.update(
        door=0.0, rack=0.0, dial=0.0, scraps_g=7.0 if clean else 0.0, collected_g=0.0
    )
    if not b.start():
        return
    if clean and not b.miss:
        start = offset(b.prep, x=-0.067, z=0.012)
        b.carry("Turner", start, release=False)

        def scrape():
            p = b.xy["Turner"]
            if abs(p[2] - b.prep[2]) < 0.016 and math.dist(p, b.prep) < 0.078:
                q = min(s["scraps_g"], 0.92)
                s["scraps_g"] -= q
                s["collected_g"] += q

        b.move("Turner", offset(start, x=0.145), 0.14, scrape)
        b.carry("Turner", b.body("Turner"))
    b.ramp("door", 1.0, 10, b.fn["washer"])
    b.ramp("rack", 1.0, 9)
    loaded = {}
    for i, name in enumerate(ware):
        if b.n == "03" and b.miss:
            continue
        level = 0 if b.n == "05" and b.miss else i
        dx = 0.10 if i != level else 0.0
        loaded[name] = (level, dx)
        b.carry(name, offset(_slots(b, 1)[level], y=dx))

    def track():
        for name, (level, dy) in loaded.items():
            b.xy[name] = offset(_slots(b, s["rack"])[level], y=dy)

    b.ramp("rack", 0.0, 9, update=track)
    b.ramp("door", 0.0, 10, b.fn["washer"])
    if not clean:
        b.ramp("dial", 0.8, 5, b.fn["washer_dial"])
        b.tick(40)


def _washer_score(b, rows):
    c = {
        "interlock": all(r["door"] > 0.85 or r["rack"] < 0.02 for r in rows),
        "stowed": _held(rows, lambda r: r["rack"] == r["door"] == 0.0),
    }
    for i, item in enumerate(_ware(b)):
        c["seat_" + item] = _settled(rows, item, _slots(b, 0)[i]) and _ordered(
            rows,
            lambda r, item=item: r["rack"] > 0.95 and r["held"] == item,
            lambda r, item=item, i=i: (
                r["rack"] > 0.95 and _at(r, item, _slots(b, 1)[i]) and not r["held"]
            ),
            lambda r: r["rack"] < 0.02 and r["door"] < 0.02,
        )
    if b.n == "04":
        c["clean"] = rows[-1]["collected_g"] > 6.5 and all(
            abs(r["scraps_g"] + r["collected_g"] - 7) < 0.001
            and (r["rack"] < 0.1 or r["scraps_g"] < 0.5)
            for r in rows
        )
    else:
        c["washing"] = (
            rows[-1]["wash_s"] > 3
            and rows[-1]["wash_ml"] > 35
            and rows[-1]["wash_C"] > 22.2
        )
        c["closed_before_start"] = all(
            r["dial"] < 0.25 or r["door"] < 0.04 and r["rack"] == 0 for r in rows
        )
        if b.n == "05":
            c["delicate"] = all(_at(r, "bowl1", b.body("bowl1"), 0.01) for r in rows)
    return c


# Portioning and cold storage ------------------------------------------------
def _site(b):
    if b.n == "05":
        return offset(b.body("prepBoard"), z=0.031)
    if b.n == "08":
        return b.points["block"]
    return b.prep


def _knife(b):
    return {"01": "knife", "05": "chefKnife", "07": "ParingKnife"}.get(
        b.n, "session_knife"
    )


def _knife_rest(b):
    knife = _knife(b)
    return b.body(knife) if knife in b.bodies else offset(_site(b), x=0.16, z=0.02)


def _cut(b):
    s = b.s
    board = _site(b)
    key = _knife(b)
    # Slice weighed on the board. Divide the measured mass using the cut plane.
    length = s["length_m"]
    if math.dist(b.xy["produce"], board) > 0.002:
        b.carry("produce", board)
    b.ramp("brace_N", 8.0)
    xcut = length * (0.165 if b.miss and b.n == "01" else 0.046)
    b.carry(key, offset(board, xcut, z=0.032), release=False)
    for _ in range(9):
        s["knife_N"] = 12.0
        material = 3.2 + 0.025 * s["raw_g"]
        if s["brace_N"] > 5 and abs(xcut) < length / 2:
            penetration = min(
                0.024 - s["depth_m"], 0.004 * max(0.0, s["knife_N"] - material) * DT
            )
            s["depth_m"] += penetration
            s["work_J"] += penetration * s["knife_N"]
        b.xy[key] = offset(board, xcut, z=0.024 - s["depth_m"])
        if s["depth_m"] >= 0.024 and s["raw_g"] > 0:
            s["piece_a_g"] = s["raw_g"] * (0.5 + xcut / length)
            s["piece_b_g"] = s["raw_g"] - s["piece_a_g"]
            s["raw_g"] = 0.0
            b.xy.pop("produce")
            b.xy.update(
                piece_a=offset(board, xcut / 2 - length / 4),
                piece_b=offset(board, xcut / 2 + length / 4),
            )
        b.tick()
    s["knife_N"] = 0.0
    b.move(key, offset(b.xy[key], z=0.12))
    b.carry(key, _knife_rest(b))
    b.ramp("brace_N", 0.0)
    if s["piece_a_g"] > 0:
        b.carry("piece_a", b.serve)
        b.carry("piece_b", offset(b.serve, x=0.16))


def _rinse(b, item, second=False, limit=0.28):
    s = b.s
    tap = offset(b.fn["second_tap"]["tip"], z=-0.12) if second else b.tap
    rate = b.fn["second_tap"]["rate_ml_s"] if second else b.flow
    b.carry(item, tap, release=False)
    dirt = item + "_soil_mg"
    wet = item + "_film_ml"
    inlet = item + ("_window_ml" if second else "_primary_ml")
    # Carry a rinse film. Dirt is removed only during actual exposure.
    s["flow_ml_s"] = rate * 0.77
    for _ in range(100):
        if s[dirt] < limit:
            break
        dv = s["flow_ml_s"] * DT
        s[inlet] += dv
        s[wet] = min(7.0, s[wet] + dv)
        s[dirt] *= math.exp(-dv / 43.0)
        b.tick()
    s["flow_ml_s"] = 0.0
    while s[wet] > 0.32:
        s[wet] *= math.exp(-DT / 0.43)
        b.tick()


def _prepare(b):
    n = b.n
    cold = n in ("04", "05", "10")
    cut = n in ("01", "05", "07", "08")
    washed = n in ("07", "08", "10")
    s = b.s
    station = _site(b)
    if cold:
        stock = {"04": "Cooler0", "05": "coldStock0", "10": "ColdStock0"}[n]
        door = b.fn["cold"][0]
        b.xy["pack"] = b.body(stock)
        s.update(
            door=0.0,
            pack_g=150.0,
            seal=1.0,
            pack_C=4.0,
            exposure_s=0.0,
            raw_g=0.0,
            scale_g=0.0,
        )

        def ingress():
            inside = math.dist(b.xy["pack"], b.body(stock)) < 0.045
            s["pack_C"] += (
                DT * ((b.plant.cold_C if inside else 22.0) - s["pack_C"]) / 120.0
            )
            s["exposure_s"] += DT * s["door"]
            on_plate = (
                "produce" in b.xy
                and math.dist(b.xy["produce"], station) < 0.01
                and s["held"] != "produce"
            )
            load = (s["raw_g"] + s.get("produce_film_ml", 0.0)) if on_plate else 0.0
            s["scale_g"] += (load - s["scale_g"]) * (1 - math.exp(-DT / 0.125))

        b.on_tick = ingress
    else:
        b.xy["produce"] = offset(b.prep, x=-0.06)
        s["raw_g"] = 82.0
    if cut:
        b.xy[_knife(b)] = _knife_rest(b)
        s.update(
            length_m={"01": 0.116, "05": 0.094, "07": 0.112, "08": 0.102}[n],
            knife_N=0.0,
            brace_N=0.0,
            depth_m=0.0,
            work_J=0.0,
            piece_a_g=0.0,
            piece_b_g=0.0,
        )
    if washed:
        if n == "08":
            b.xy["second"] = offset(b.prep, x=0.06)
        for item in ["produce", "second"] if n == "08" else ["produce"]:
            s.update(
                {
                    item + "_soil_mg": 24.0 if item == "produce" else 14.0,
                    item + "_film_ml": 0.0,
                    item + "_primary_ml": 0.0,
                    item + "_window_ml": 0.0,
                }
            )
        s["flow_ml_s"] = 0.0
    if not b.start():
        return

    if cold:
        b.ramp("door", 0.88, 10, door)
        b.carry("pack", offset(station, y=0.10))
        b.ramp("door", 0.0, 10, door)
        b.ramp("seal", 0.0)
        b.xy["produce"] = station
        # A 60 g portion leaves the opened container in measured increments.
        for _ in range(20):
            delta = min(s["pack_g"], 30.0 * DT * (1 - s["seal"]))
            s["raw_g"] += delta
            s["pack_g"] -= delta
            b.tick()
        b.ramp("seal", 1.0)
    if washed:
        for item in ["produce", "second"] if n == "08" else ["produce"]:
            if n == "08":
                # Reverse the two stations while preserving total rinsing in the control.
                _rinse(b, item, second=not b.miss, limit=2.5)
                _rinse(b, item, second=b.miss)
            elif not b.miss:
                _rinse(b, item)
            b.carry(item, station if item == "produce" else offset(b.serve, y=0.1))
    if cold:
        b.wait(lambda: 59.5 < s["scale_g"] < 60.5)
    if cut:
        _cut(b)
    elif cold:
        b.carry("produce", b.serve)
    if cold and not (n == "05" and b.miss):
        b.ramp("door", 0.88, 10, door)
        b.carry("pack", offset(b.body(stock), z=0.125 if n == "04" and b.miss else 0.0))
        b.ramp("door", 0.0, 10, door)


def _prep_score(b, rows):
    n = b.n
    e = rows[-1]
    c = {}
    if n in ("04", "05", "10"):
        src = b.body({"04": "Cooler0", "05": "coldStock0", "10": "ColdStock0"}[n])
        c.update(
            cold=0.0 < e["exposure_s"] < 29.0 and max(r["cold_C"] for r in rows) < 15.0,
            transfer=_ordered(
                rows,
                lambda r: r["door"] > 0.7 and _at(r, "pack", src),
                lambda r: r["door"] < 0.04 and _at(r, "pack", offset(_site(b), y=0.10)),
                lambda r: r["raw_g"] >= 59 and r["seal"] < 0.05,
                lambda r: r["seal"] > 0.98 and r["door"] > 0.7,
                lambda r: _at(r, "pack", src) and r["door"] < 0.04,
            ),
            sealed=_held(rows, lambda r: r["seal"] > 0.98 and r["door"] < 0.04),
            restored=_settled(rows, "pack", src),
            conserved=all(
                abs(
                    r["pack_g"]
                    + r["raw_g"]
                    + r.get("piece_a_g", 0.0)
                    + r.get("piece_b_g", 0.0)
                    - 150
                )
                < 0.01
                for r in rows
            ),
            dose=abs(e["pack_g"] - 90) < 1
            and any(abs(r["scale_g"] - 60) < 0.5 for r in rows),
        )
        if n == "10":
            c["reweighed"] = _ordered(
                rows,
                lambda r: r["produce_primary_ml"] > 60 and r["flow_ml_s"] > 0,
                lambda r: abs(r["scale_g"] - 60) < 0.5 and r["produce_film_ml"] < 0.4,
                lambda r: _at(r, "produce", b.serve),
            )
    if n in ("01", "05", "07", "08"):
        total = e["piece_a_g"] + e["piece_b_g"]
        c.update(
            accounted=all(
                abs(
                    r["raw_g"]
                    + r["piece_a_g"]
                    + r["piece_b_g"]
                    + r.get("pack_g", 0.0)
                    - (150 if n == "05" else 82)
                )
                < 0.001
                for r in rows
            ),
            cut=total > 0 and e["work_J"] > 0.20 and e["depth_m"] >= 0.0239,
            portioned=0.50 * total < e["piece_a_g"] <= 0.58 * total
            and abs(total - (60 if n == "05" else 82)) < 0.01,
            sequence=_ordered(
                rows,
                lambda r: (
                    r["brace_N"] > 5
                    and "produce" in r["xyz_m"]
                    and _at(r, "produce", _site(b))
                ),
                lambda r: (
                    r["knife_N"] > 8
                    and r["brace_N"] > 5
                    and r["depth_m"] > 0.006
                    and r["held"] == _knife(b)
                    and math.dist(r["xyz_m"][_knife(b)], _site(b)) < 0.04
                ),
                lambda r: r["piece_b_g"] > 0 and r["knife_N"] < 0.1,
            ),
            knife_safe=_lift(rows, _knife(b))
            and _settled(rows, _knife(b), _knife_rest(b)),
            sorted=total > 0
            and _settled(rows, "piece_a", b.serve)
            and _settled(rows, "piece_b", offset(b.serve, x=0.16)),
        )
    else:
        c["delivered"] = "produce" in e["xyz_m"] and _settled(rows, "produce", b.serve)
    if n in ("07", "08", "10"):
        for item in ["produce", "second"] if n == "08" else ["produce"]:
            c[item + "_washed"] = (
                e[item + "_soil_mg"] < 0.5 and e[item + "_primary_ml"] > 65
            )
            c[item + "_dry"] = e[item + "_film_ml"] < 0.4 and e["flow_ml_s"] < 0.01
            if n in ("07", "08"):
                c[item + "_drain_before_cut"] = _ordered(
                    rows,
                    lambda r, item=item: (
                        r[item + "_primary_ml"] > 65
                        and r[item + "_soil_mg"] < 0.5
                        and r[item + "_film_ml"] < 0.4
                        and r["depth_m"] == 0
                    ),
                    lambda r: r["depth_m"] > 0.006 and r["knife_N"] > 8,
                )
            if n == "08":
                c[item + "_two_sinks"] = _ordered(
                    rows,
                    lambda r, item=item: (
                        r[item + "_window_ml"] > 45 and r[item + "_primary_ml"] == 0
                    ),
                    lambda r, item=item: (
                        r[item + "_primary_ml"] > 45 and _at(r, item, b.tap)
                    ),
                )
        if n == "08":
            c["second_packed"] = _settled(rows, "second", offset(b.serve, y=0.1))
    return c


def _pair(b):
    tray = b.n == "06"
    site = b.prep if tray else b.points["low"]
    drop = b.points["rear_pass"] if tray else b.serve
    amounts = (45.0, 75.0) if tray else (40.0, 80.0)
    return site, drop, amounts


def _weigh(b):
    start, end, amounts = _pair(b)
    s = b.s
    s.update(supply_g=150.0, a_g=0.0, b_g=0.0, seal=0.0, flow_g_s=0.0)
    b.xy.update(a=offset(start, x=-0.09), b=offset(start, x=0.09))
    tray = b.n == "06"
    if tray:
        b.xy.update(Turner=b.body("Turner"), tray=offset(start, y=-0.20))
    if not b.start():
        return
    for i, name in enumerate("ab"):
        target = amounts[1 - i if b.miss else i]
        while s[name + "_g"] < target - 0.01:
            s["flow_g_s"] = min(
                48.0, (target - s[name + "_g"]) / DT, s["supply_g"] / DT
            )
            q = s["flow_g_s"] * DT
            s[name + "_g"] += q
            s["supply_g"] -= q
            b.tick()
        s["flow_g_s"] = 0.0
        b.tick(3)
    if tray:

        def follow():
            for x, name in zip((-0.09, 0.09), "ab"):
                b.xy[name] = offset(b.xy["tray"], x=x, z=0.018)

        for x, name in zip((-0.09, 0.09), "ab"):
            b.carry(name, offset(b.xy["tray"], x=x, z=0.018))
        b.carry("tray", end, update=follow)
        b.carry("Turner", offset(b.points["serve"], x=0.05))
    else:
        b.ramp("seal", 1.0)
        for x, name in zip((-0.09, 0.09), "ab"):
            b.carry(name, offset(end, x=x))


def _weigh_score(b, rows):
    start, end, amounts = _pair(b)
    tray = b.n == "06"
    e = rows[-1]
    c = {
        "balanced": all(
            abs(r["a_g"] + r["b_g"] + r["supply_g"] - 150) < 0.001 for r in rows
        ),
        "measured": all(
            abs(e[item + "_g"] - target) < 1.0 for item, target in zip("ab", amounts)
        ),
        "transfer": _ordered(
            rows,
            lambda r: r["a_g"] > 30 and r["b_g"] == 0,
            lambda r: r["b_g"] > 30 and r["flow_g_s"] == 0,
            lambda r: r["xyz_m"]["a"][2] > start[2] + 0.10,
        ),
    }
    for item, x in zip("ab", (-0.09, 0.09)):
        c[item + "_delivered"] = _settled(
            rows, item, offset(end, x=x, z=0.018 if tray else 0.0)
        )
    if tray:
        c.update(
            staged=_settled(rows, "Turner", offset(b.points["serve"], x=0.05)),
            together=_lift(rows, "tray")
            and all(
                _at(r, "a", offset(r["xyz_m"]["tray"], x=-0.09, z=0.018), 0.01)
                and _at(r, "b", offset(r["xyz_m"]["tray"], x=0.09, z=0.018), 0.01)
                for r in rows
                if r["held"] == "tray"
            ),
        )
    else:
        c["sealed"] = (
            all(r["seal"] > 0.98 for r in rows if r["held"]) and e["seal"] > 0.98
        )
    return c


_GROUPS = (
    ("01E 02E 03E 04E 05E 06E 09E", _transfer, _transfer_score),
    ("07E 10E", _closure, _closure_score),
    ("01M 02P 02M 08M 08E", _water, _water_score),
    ("03P 06M 07M", _hob, _hob_score),
    ("03M 04M 05M", _washer, _washer_score),
    ("09M 10M", _oven, _oven_score),
    ("01P 04P 05P 07P 08P 10P", _prepare, _prep_score),
    ("06P 09P", _weigh, _weigh_score),
)
_TASKS = {k: (drive, judge) for ids, drive, judge in _GROUPS for k in ids.split()}
VARIANTS = ("reference", "noop", "near_miss")


def score(key, rows):
    """Score a recorded 10 Hz trajectory independently of the controller."""
    _, judge = _TASKS[key]
    if not rows:
        raise ValueError("No samples")
    json.dumps(rows, allow_nan=False)
    b = Bench(key, "reference")
    checks = judge(b, rows)
    checks["continuous"] = all(
        abs(r["time_s"] - i * DT) < 1.0e-5 for i, r in enumerate(rows)
    )
    checks["released"] = _held(rows, lambda r: r["held"] is None)
    return {"success": all(checks.values()), "checks": checks}


def run(key, variant="reference"):
    """Generate a CPU rollout with measured intermediate states and its score."""
    drive, _ = _TASKS[key]
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}")
    b = Bench(key, variant)
    drive(b)
    b.tick(HOLD)
    return {
        "key": key,
        "variant": variant,
        "mode": "cpu_kinematic",
        "sample_hz": round(1 / DT),
        "rows": b.rows,
        **score(key, b.rows),
    }


def export(directory, keys=None, variants=VARIANTS):
    """Write one JSON file per task/variant, plus a searchable manifest."""
    root = Path(directory)
    root.mkdir(exist_ok=True, parents=True)
    index = []
    for key in keys or catalog():
        for variant in variants:
            trace = run(key, variant)
            filename = f"{key}_{variant}.json"
            (root / filename).write_text(json.dumps(trace, allow_nan=False) + "\n")
            rows = trace.pop("rows")
            index.append(
                dict(
                    **trace,
                    file=filename,
                    samples=len(rows),
                    duration_s=rows[-1]["time_s"],
                )
            )
    (root / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--key", choices=sorted(catalog()), action="append")
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    args = parser.parse_args()
    batch = export(args.out, args.key, args.variant or VARIANTS)
    print(f"Saved {len(batch)} rollouts in {args.out}")
    if any(x["success"] != (x["variant"] == "reference") for x in batch):
        raise SystemExit("Reference checks failed or a counterexample passed.")
