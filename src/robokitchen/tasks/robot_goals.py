"""Reusable goal measurements. Only the simulator owns the ground truth."""

from itertools import pairwise

import numpy as np


def measure(env):
    live = env.live
    stats = live.stats
    pieces = {}
    if env.food is not None:
        for key, obj in env.food.pieces.items():
            if key in env.food.pending:
                continue
            p, r = env.read(key)
            b = obj.tissue
            local = {}
            for name in ("board", "skillet", "wok", "bowl"):
                origin, R = env.read(name)
                local[name] = (R.T @ (p - origin)).tolist()
            contacts = {x for pair in env.hits if key in pair for x in pair if x != key}
            pieces[key] = dict(
                kind=b.kind,
                local=local,
                height_m=float(p[2]),
                upright=float(abs(r[2, 2])),
                support=sorted(contacts & {"board", "wok", "skillet", "bowl"}),
                released=not any(x.startswith("robot_") for x in contacts),
                mean_C=float(np.average(b.v.T, weights=b.cell_mass)),
                soft=float(b.v.soft.mean()),
                brown=float(b.v.brown.mean()),
                max_char=float(b.v.char.max()),
            )
    return dict(
        pieces=pieces,
        water_ml={
            key: stats[key + "_ml"]
            for key in ("supplied", "volume", "overflow", "missed")
        },
        flow_ml_s=stats["flow_ml_s"],
        drain=stats["drain"],
        burner_W=stats["burners_W"],
        pan_C=stats["pans_C"],
        pan_input_W={k: float(p.power.sum()) for k, p in live.pans.items()},
        splits=len(env.food.events) if env.food else 0,
    )


def supported(item, name):
    if name not in item["support"] or not item["released"]:
        return False
    x, y, z = item["local"][name]
    if name == "board":
        return (
            abs(x) < 0.216
            and abs(y) < 0.166
            and 0.031 < z < 0.06
            and item["upright"] > 0.90
        )
    if name == "bowl":
        return np.hypot(x, y) < 0.135 and 0.005 < z < 0.132
    return np.hypot(x, y) < (0.114 if name == "skillet" else 0.135) and 0 < z < 0.07


def initial_checks(spec, row):
    goal = spec["goal"]
    kind = goal["type"]
    checks = {"cold_burners": max(row["burner_W"]) < 1, "intact": not row["splits"]}
    if kind == "faucet":
        checks["stream"] = row["flow_ml_s"] > 10 and row["drain"] > 0.95
    if kind in ("preheat", "cook"):
        checks["cold_pan"] = max(row["pan_C"].values()) < 35
    for key, part in spec.get("food", {}).items():
        name = part["support"]
        item = row["pieces"].get(key)
        checks[key] = bool(
            item
            and item["kind"] == part["kind"]
            and supported(item, name)
            and np.linalg.norm(np.array(item["local"][name][:2]) - part["xy_m"]) < 0.032
            and item["mean_C"] < 35
            and item["brown"] < 0.001
        )
    return checks


def score(spec, rows):
    n = spec["hold_ticks"]
    if len(rows) <= n:
        raise ValueError("Incomplete goal window")
    valid = initial_checks(spec, rows[0])
    if not all(valid.values()):
        raise ValueError(f"Invalid physical reset {valid}")
    end = rows[-n:]
    goal = spec["goal"]
    kind = goal["type"]
    hz = spec["control_hz"]
    checks = {"burners_off": all(max(row["burner_W"]) < 1 for row in end)}
    summary = {}
    if kind == "faucet":
        checks["flow_stopped"] = all(
            row["flow_ml_s"] <= goal["max_flow_ml_s"]
            and row["drain"] > 0.95
            and row["water_ml"]["volume"] <= goal["max_remaining_ml"]
            for row in end
        )
        a, b = (row["water_ml"] for row in (rows[0], rows[-1]))
        checks["waste"] = b["supplied"] - a["supplied"] <= goal["max_waste_ml"]
        checks["no_spill"] = all(b[v] - a[v] < 0.01 for v in ("overflow", "missed"))
    if kind == "preheat":
        for name, key in [("skillet", "range_C"), ("wok", "wok_C")]:
            lo, hi = goal[key]
            checks[name + "_ready"] = all(lo <= row["pan_C"][name] <= hi for row in end)
        at = next(
            (r["pan_C"] for r in rows if r["pan_C"]["wok"] >= goal["checkpoint_C"]),
            None,
        )
        checks["lead"] = at is not None and at["skillet"] - at["wok"] >= goal["lead_C"]
    if spec.get("food"):
        checks["intact"] = all(
            row["splits"] == 0 and set(row["pieces"]) == set(spec["food"])
            for row in rows
        )
        for key, part in spec["food"].items():
            support = "board" if kind == "board" else goal["service"]
            pieces = [r["pieces"].get(key) for r in end]
            checks[key + "_placed"] = all(
                p and p["kind"] == part["kind"] and supported(p, support)
                for p in pieces
            )
            if not checks[key + "_placed"]:
                continue
            checks[key + "_stable"] = all(
                np.linalg.norm(np.subtract(a["local"][support], b["local"][support]))
                < 0.005
                for a, b in pairwise(pieces)
            )
            if kind == "board" and checks["intact"]:
                start = rows[0]["pieces"][key]
                trace = [r["pieces"][key] for r in rows]
                if key in goal["guards"]:
                    checks[key + "_untouched"] = all(
                        np.linalg.norm(
                            np.subtract(p["local"]["board"], start["local"]["board"])
                        )
                        < goal["max_disturbance_m"]
                        for p in trace
                    )
                else:
                    checks[key + "_target"] = all(
                        np.linalg.norm(
                            np.subtract(p["local"]["board"][:2], goal["targets_m"][key])
                        )
                        <= goal["tolerance_m"]
                        for p in pieces
                    )
                    checks[key + "_lifted"] = any(
                        p["height_m"] >= start["height_m"] + goal["lift_m"]
                        and "board" not in p["support"]
                        for p in trace
                    )
    if kind == "cook" and checks["intact"]:
        checks["deadline"] = (len(rows) - 1) / hz <= goal["deadline_s"]
        if "wok_ceiling_C" in goal:
            checks["gentle"] = (
                max(r["pan_C"]["wok"] for r in rows) <= goal["wok_ceiling_C"]
            )
        contact = []
        entries = {}
        servings = []
        for key, g in goal["targets"].items():
            pan = g["support"]
            trace = [r["pieces"][key] for r in rows]
            hot = {i for i, p in enumerate(trace) if pan in p["support"]}
            contact.append(hot)
            checks[key + "_contact"] = len(hot) >= goal["min_contact_s"] * hz
            checks[key + "_correct_pan"] = not any(
                v in p["support"] for p in trace for v in {"skillet", "wok"} - {pan}
            )
            if not hot:
                continue
            first, last = min(hot), max(hot)
            serving = next(
                (i for i, p in enumerate(trace) if "bowl" in p["support"]), None
            )
            entries[key] = first
            a, b = goal["entry_C"][pan]
            checks[key + "_preheat"] = a <= rows[first]["pan_C"][pan] <= b
            checks[key + "_through"] = (
                max(trace[i]["mean_C"] for i in hot) >= g["mean_C"]
            )
            checks[key + "_rest"] = last >= goal["rest_s"] * hz and all(
                max(r["burner_W"]) < 1
                for r in rows[last - round(goal["rest_s"] * hz) + 1 :]
            )
            checks[key + "_served"] = (
                serving is not None
                and serving > last
                and all(
                    p["mean_C"] >= g["serve_C"]
                    and p["soft"] >= g["soft"]
                    and g["brown"] <= p["brown"] <= g["max_brown"]
                    and p["max_char"] <= g["max_char"]
                    for p in trace[-n:]
                )
            )
            joules = sum(row["pan_input_W"][pan] for row in rows[1 : last + 1]) / hz
            checks[pan + "_heated"] = joules >= goal["min_input_J"]
            if serving is not None:
                servings.append(serving)
            summary[key] = dict(
                entry_s=first / hz,
                entry_C=rows[first]["pan_C"][pan],
                contact_s=len(hot) / hz,
                last_contact_s=last / hz,
                service_s=None if serving is None else serving / hz,
                pan_energy_J=joules,
            )
        if len(contact) > 1:
            checks["simultaneous"] = (
                len(set.intersection(*contact)) >= goal["overlap_s"] * hz
            )
        if "stagger_s" in goal:
            lo, hi = goal["stagger_s"]
            checks["order"] = (
                len(entries) == 2
                and lo * hz <= entries["cap"] - entries["green"] <= hi * hz
            )
        if "service_gap_s" in goal:
            checks["together"] = (
                len(servings) == len(spec["food"])
                and max(servings) - min(servings) <= goal["service_gap_s"] * hz
            )
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(
        success=all(checks.values()),
        checks=checks,
        events=summary,
        final={k: rows[-1][k] for k in ("pieces", "flow_ml_s", "burner_W", "pan_C")},
    )
