"""Evidence from the independent kitchens. Goal and clock verdicts stay separate."""

import math

import numpy as np


def measure(env):
    v = env.live
    m = v.model
    spec = env.spec
    g = spec["goal"]
    row = dict(
        travel={key: v.state[key] for key in spec["watch"]},
        idle=bool(
            not any(m.power)
            and not m.water_flow
            and not any(
                v.state.get(v.fn.get(key), 0.0)
                for key in ("oven_dial", "washer_dial", "hood")
            )
        ),
        spill_ml=m.spill,
        flow_ml_s=m.water_flow,
        water_ml=m.supplied - v.start_supply,
        retained_ml=m.volume,
        drained_ml=m.drained - v.start_drain,
        wash_s=m.wash_s,
        wash_C=m.wash_C,
        oven_C=m.oven_C,
        rack_C=m.rack_C,
        cold_C=m.cold_C,
        ice_C=m.ice_C,
    )
    if g["type"] == "cold":
        row["stock_m"] = max(
            float(np.linalg.norm(env.read(n)[0] - x))
            for n, x in v.initial_positions.items()
        )
    if "pan" in g:
        name = g["pan"]
        pot = m.pots[name]
        row.update(
            pan_C=pot.base,
            handle_C=pot.handle,
            pan_J=pot.heat_J,
            on_hob=v.contacts.get(g["dial"]) == name,
            watts=pot.watts,
            water_g=pot.water_g,
            steam_g=pot.steam_g,
            spilled_g=pot.escaped_g,
            extracted=m.captured,
        )
    if v.piece:
        f = m.food
        p, rot = env.read("serving")
        target = np.array(v.fn["stations"]["serve"])
        target[2] += v.height / 2
        supports = [
            pair[1] if pair[0] == "serving" else pair[0]
            for pair in env.hits
            if "serving" in pair
        ]
        row.update(
            on=v.cooked_on,
            core_C=f.core,
            surface_C=f.surface,
            moisture_g=f.water_g,
            soft=f.soft,
            brown=f.brown,
            char=f.char,
            dwell_s=f.seconds,
            error_m=float(np.linalg.norm(p - target)),
            xyz_m=p.tolist(),
            supported=bool(
                supports and not any(n.startswith("robot_") for n in supports)
            ),
            flat=bool(abs(rot[2, 2]) > 0.92),
        )
    return row


def score(spec, rows):
    g = spec["goal"]
    kind = g["type"]
    n = spec["hold_ticks"]
    if len(rows) <= n:
        raise ValueError("Incomplete hold")
    start = rows[0]
    end = rows[-n:]
    checks = {
        "off": all(r["idle"] for r in end),
        "deadline": len(rows) - 1 <= spec["max_steps"],
        "dry_floor": all(r["spill_ml"] < 0.1 for r in rows),
    }
    if kind in ("access", "cold", "wash", "oven"):
        order = g["order"]
        events = []
        for key in order:
            events.append(
                next((i for i, r in enumerate(rows) if r["travel"][key] >= 0.60), None)
            )
        checks["order"] = all(t is not None for t in events) and all(
            b >= a + 3 for a, b in zip(events, events[1:])
        )
        checks["separate"] = all(
            t is not None and rows[t]["travel"][k] < 0.1
            for k, t in zip(order, events[1:])
        )
        checks["reset"] = all(start["travel"][k] < 0.1 for k in order)
        checks["closed"] = all(r["travel"][k] <= 0.09 for k in order for r in end)
        duration = 30 if kind == "cold" else 10

        def held_open(key):
            count = 0
            for r in rows:
                count = count + 1 if r["travel"][key] >= 0.60 else 0
                if count >= duration:
                    return True
            return False

        checks["cycle"] = all(held_open(k) for k in order)
        if kind == "cold":
            checks.update(
                retained=max(r["stock_m"] for r in rows) < 0.055,
                ingress=max(r["cold_C"] for r in rows) > start["cold_C"] + 0.25
                and max(r["ice_C"] for r in rows) > start["ice_C"] + 0.3,
                cooling=end[-1]["cold_C"] < max(r["cold_C"] for r in rows) - 0.03
                and end[-1]["ice_C"] < max(r["ice_C"] for r in rows) - 0.03,
            )
        if kind == "wash":
            checks["latched"] = all(
                r["travel"][g["door"]] < 0.10
                for r in rows
                if r["travel"][g["switch"]] > 0.18
            )
            checks["heating"] = all(
                r["wash_s"] >= g["wash_s"] and r["wash_C"] > 22.6 for r in end
            )
            checks["after"] = events[-1] is not None and all(
                r["wash_s"] < 0.01 for r in rows[: events[-1]]
            )
        if kind == "oven":
            checks["preheat"] = all(
                g["air_C"][0] <= r["oven_C"] <= g["air_C"][1]
                and r["rack_C"] >= g["rack_C"]
                for r in end
            )
            checks["cold_start"] = start["oven_C"] <= 24
            checks["sequence"] = all(
                r["travel"][g["door"]] < 0.10
                for r in rows
                if r["travel"][g["switch"]] > 0.05
            )
    if "first_ml" in g:
        stop = next(
            (
                i
                for i, r in enumerate(rows)
                if r["water_ml"] >= g["first_ml"]
                and i + 10 <= len(rows)
                and all(x["flow_ml_s"] < 1 for x in rows[i : i + 10])
            ),
            None,
        )
        checks["pulses"] = stop is not None and any(
            r["flow_ml_s"] > 20 and r["water_ml"] > rows[stop]["water_ml"] + 50
            for r in rows[stop + 10 :]
        )
        checks["volume"] = all(
            g["volume_ml"][0] <= r["water_ml"] <= g["volume_ml"][1]
            and r["retained_ml"] < 25
            and r["flow_ml_s"] < 0.1
            for r in end
        )
        checks["drain"] = end[-1]["drained_ml"] >= end[-1]["water_ml"] - 26
    if kind == "temper":
        checks["pan"] = all(
            r["on_hob"]
            and r["pan_J"] > 3000
            and g["pan_C"][0] <= r["pan_C"] <= g["pan_C"][1]
            for r in end
        )
        boost = [i for i, r in enumerate(rows) if r["watts"] > g["boost_W"]]
        checks["stage"] = (
            len(boost) >= 20
            and sum(
                35 < r["watts"] < g["boost_W"] * 0.63 and r["pan_C"] > g["pan_C"][0] - 9
                for r in rows[boost[19] + 1 :]
            )
            >= 20
        )
        checks["cold_start"] = start["pan_C"] <= 24
    if kind in ("plate", "dish"):
        checks["transport"] = (
            start["error_m"] > 0.09
            and max(r["xyz_m"][2] for r in rows) > start["xyz_m"][2] + g["lift_m"]
        )
        checks["serve"] = all(
            r["supported"]
            and r["on"] is None
            and r["flat"]
            and r["error_m"] < g["tol_m"]
            for r in end
        )
        checks["rest"] = (
            max(math.dist(r["xyz_m"], end[-1]["xyz_m"]) for r in end) < 0.006
        )
        if kind == "plate":
            checks["raw"] = max(r["core_C"] for r in rows) < 25
        else:
            if start["pan_C"] > 24 or start["core_C"] > 24 or start["on"] is not None:
                raise ValueError("invalid cold reset")
            entry = next((i for i, r in enumerate(rows) if r["on"]), None)
            checks["entry"] = (
                entry is not None
                and g["entry_C"][0] <= rows[entry]["pan_C"] <= g["entry_C"][1]
                and rows[entry]["on_hob"]
            )
            checks["contact"] = (
                all(r["on"] in (None, g["pan"]) for r in rows)
                and sum(r["on"] == g["pan"] and r["watts"] > 0 for r in rows) >= 20
            )
            checks["hot"] = all(
                r["core_C"] >= g["serve_C"]
                and r["soft"] >= g["soft"]
                and r["dwell_s"] >= g["contact_s"]
                for r in end
            )
            checks["finish"] = all(
                g["brown"][0] <= r["brown"] <= g["brown"][1] and r["char"] <= 0.035
                for r in end
            )
            last = max(
                (i for i, r in enumerate(rows) if r["on"] == g["pan"]), default=-1
            )
            checks["shutdown"] = (
                last >= 9
                and rows[last]["dwell_s"] >= g["contact_s"]
                and all(r["watts"] == 0 for r in rows[last - 9 :])
                and all(r["on"] == g["pan"] for r in rows[last - 9 : last + 1])
            )
            checks["ceiling"] = max(r["pan_C"] for r in rows) <= g["ceiling_C"]
            if spec.get("liquid_ml"):
                checks["broth"] = all(
                    r["water_g"] > 5 and r["spilled_g"] < 0.5 for r in end
                )
                if g["method"] == "simmer":
                    checks["boil"] = end[-1]["steam_g"] > 0.3
    return {"success": all(checks.values()), "checks": checks}


def validate(spec, require):
    import re

    g = spec["goal"]
    k = g["type"]
    allowed = {
        "access": ("prep", "cleanup"),
        "wash": ("cleanup",),
        "water": ("prep", "cleanup"),
        "oven": ("prep",),
        "cold": ("prep", "cleanup"),
        "plate": ("pick_place",),
        "temper": ("prep",),
        "dish": ("cook",),
    }
    require(
        k in allowed and spec["category"] in allowed[k],
        "unsupported category or evaluator",
    )
    watch = spec["watch"]
    require(
        isinstance(watch, list)
        and len(set(watch)) == len(watch)
        and all(re.fullmatch("[A-Za-z][a-zA-Z_0-9]*", x) for x in watch),
        "invalid joint list",
    )
    require(math.isfinite(spec["heading_rad"]), "heading")

    def interval(key, lo, hi):
        a, b = g[key]
        require(lo <= a < b <= hi, key)

    need_food = k in ("dish", "plate")
    require(need_food == ("portion" in spec), "portion reset")
    if need_food:
        require(
            spec["portion"]
            in "tofu lotus shrimp eggplant carrot pepper potato beef mushroom zucchini squash scallop".split(),
            "unknown portion",
        )
        require(
            0.04 <= g["lift_m"] <= 0.18 and 0.01 < g["tol_m"] < 0.05, "carry bounds"
        )
    if k in ("access", "cold", "wash", "oven"):
        require(
            g["order"]
            and len(set(g["order"])) == len(g["order"])
            and set(g["order"]) <= set(watch),
            "door order",
        )
        if k in ("wash", "oven"):
            require(
                g["switch"] in watch and g["door"] in g["order"], "appliance binding"
            )
            if k == "oven":
                interval("air_C", 25, 240)
                require(22 < g["rack_C"] < g["air_C"][1], "rack")
            else:
                require(0 < g["wash_s"] < spec["timeout_s"], "wash duration")
    if k == "water" or "first_ml" in g:
        interval("volume_ml", g["first_ml"] + 50, 2200)
        require(g["first_ml"] > 30, "first pulse")
    if k in ("dish", "temper"):
        require(g["pan"] and g["dial"] in watch, "burner binding")
    if k == "temper":
        interval("pan_C", 35, 200)
        require(g["boost_W"] > 60, "boost")
    wet = k == "dish" and g["method"] in {"simmer", "poach"}
    require(wet == ("liquid_ml" in spec), "liquid reset")
    if wet:
        require(10 <= spec["liquid_ml"] <= 500, "liquid volume")
    if k == "dish":
        interval("entry_C", 40, g["ceiling_C"])
        interval("brown", 0, 1)
        require(
            g["entry_C"][0] < g["target_C"] < g["entry_C"][1]
            and 35 <= g["serve_C"] < g["target_C"] <= 180
            and 0 < g["soft"] < 1
            and 0 < g["contact_s"] < spec["timeout_s"]
            and g["full_W"] > 100,
            "cook bounds",
        )
