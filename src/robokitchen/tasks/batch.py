"""Private full-portion measurements and trajectory judge, independent of the policy.

The fast regression backend supplies explicit contacts. Isaac computes them. This
judge only sees physical samples and never consumes a recipe step or fixture label.
"""

import math
from itertools import combinations

METHODS = set(
    [
        "stagger",
        "return",
        "waves",
        "sweat",
        "parallel",
        "poach",
        "simmer",
        "chill",
        "vent",
        "braise",
        "tip",
        "scoop",
        "flip",
        "recover",
        "drain",
        "rest",
        "glaze",
        "crust",
        "baste",
        "coast",
        "dress",
        "split",
        "carry_pan",
        "carry_plate",
        "skim",
        "alternate",
        "hold",
        "rotate",
        "flash",
        "wet_dry",
        "reduce",
        "soften",
        "dry_wet",
        "low_chill",
        "low_hot",
        "deglaze",
        "rack",
        "dispatch",
        "nest",
        "reheat",
    ]
)


def items(spec):
    if "food" in spec:
        return {k: v["kind"] for k, v in spec["food"].items()}
    return {v["id"]: v["kind"] for v in spec["portions"]}


def validate(spec, require):
    g = spec["goal"]
    first = spec["scene"] == "scenes/kitchen_01/scene.usda"
    require(spec["category"] == "cook" and g["method"] in METHODS, "cook method")
    require(
        first == ("food" in spec) and first != ("portions" in spec), "reset mechanism"
    )
    parts = list(spec["food"].values()) if first else spec["portions"]
    require(
        4 <= len(parts) <= 32
        and len(items(spec)) == len(parts)
        and 0 < g["split"] < len(parts),
        "groups",
    )
    require(
        all(
            p["support"] == ("board" if first else "prep")
            and all(abs(v) < 0.18 for v in p["xy_m"])
            for p in parts
        ),
        "cold staging",
    )
    require(
        all(
            math.dist(a["xy_m"], b["xy_m"]) >= (0.06 if first else 0.048)
            for a, b in combinations(parts, 2)
        ),
        "initial overlap",
    )
    require(
        (
            first
            and g["service"] == "bowl"
            and set(items(spec).values()) <= {"mushroom", "zucchini"}
        )
        or (not first and g["service"] in g["zones"]),
        "unbound destination",
    )
    require(
        g["pan"] == g["pans"][0]["name"] and g["dial"] == g["pans"][0]["dial"], "pan"
    )
    require(
        len(g["pans"]) == 1 + (g["method"] in ("wet_dry", "dry_wet", "parallel")),
        "vessel count",
    )
    for p in g["pans"]:
        require(
            0 < p["radius_m"] < 0.3 and p["full_W"] > 100 and p["capacity_J_K"] > 0,
            "pan properties",
        )
        require(first or p["dial"] in spec["watch"], "burner")
    require(
        0 <= spec.get("liquid_ml", 0) <= 500
        and 0 < g["max_service_s"]
        and 0
        < g["min_contact_s"]
        < g["max_contact_s"]
        < g["deadline_s"]
        <= spec["timeout_s"],
        "limits",
    )


def measure(env):
    g = env.spec["goal"]
    v = env.live
    parts = {}
    pans = {}
    if "food" in env.spec:
        from .robot_goals import measure as read_board
        from .robot_goals import supported

        board = read_board(env)
        for name in [p["name"] for p in g["pans"]]:
            pans[name] = dict(
                C=float(board["pan_C"][name]),
                W=float(board["pan_input_W"][name]),
                water=0.0,
                steam=0.0,
                lost=0.0,
                tilt=0.0,
                near=False,
            )
        for key, x in board["pieces"].items():
            place = next(
                (s for s in ("skillet", "wok", "board", "bowl") if supported(x, s)),
                None,
            )
            parts[key] = dict(
                kind=x["kind"],
                site="prep" if place == "board" else place,
                xyz=env.read(key)[0].tolist(),
                normal=float(env.read(key)[1][2, 2]),
                C=x["mean_C"],
                soft=x["soft"],
                brown=x["brown"],
                char=x["max_char"],
            )
        off = max(board["burner_W"]) < 1
    else:
        m = v.model
        zones = v.fn["stations"]
        off = not any(m.power) and m.water_flow < 0.1
        for pan in g["pans"]:
            name = pan["name"]
            p, r = env.read(name)
            a = m.pots[name]
            pans[name] = dict(
                C=float(a.base),
                W=float(a.watts),
                water=float(a.water_g),
                steam=float(a.steam_g),
                lost=float(a.escaped_g),
                tilt=1 - float(r[2, 2]),
                near=math.dist(p[:2], zones[g["service"]][:2]) < 0.25,
            )
        for key, x in v.portion_state().items():
            p = x["xyz_m"]
            site = x["on"]
            if (
                site is None
                and x["contacts"]
                and not any(c.startswith("robot_") for c in x["contacts"])
            ):
                # Require real support near the station height, not just an XY hit.
                sites = [
                    (math.dist(p[:2], z[:2]), n)
                    for n, z in zones.items()
                    if -0.003 < p[2] - z[2] < 0.055 and math.dist(p[:2], z[:2]) < 0.151
                ]
                if sites:
                    site = min(sites)[1]
            parts[key] = dict(
                kind=x["kind"],
                site=site,
                xyz=p,
                normal=x["normal_z"],
                C=x["core_C"],
                soft=x["soft"],
                brown=x["brown"],
                char=x["char"],
                faces=x["face_brown"],
            )
    return dict(parts=parts, pans=pans, off=bool(off))


def longest(mask):
    run = best = 0
    for flag in mask:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def score(spec, rows, *, sample_hz=None):
    hz = sample_hz or spec["control_hz"]
    n = math.ceil(spec["hold_ticks"] * hz / spec["control_hz"])
    g = spec["goal"]
    method = g["method"]
    pan = g["pan"]
    other = g["pans"][-1]["name"]
    dest = g["service"]
    kinds = items(spec)
    ids = list(kinds)
    a, b = ids[: g["split"]], ids[g["split"] :]
    if len(rows) <= n:
        return dict(success=False, checks={"complete": False})
    identity = all(
        set(r["parts"]) == set(ids)
        and all(p["kind"] == kinds[k] for k, p in r["parts"].items())
        for r in rows
    )
    if not identity:
        return dict(success=False, checks={"identity": False})
    end = rows[-n:]
    hot = [r["pans"][pan] for r in rows]
    loc = {k: [r["parts"][k]["site"] for r in rows] for k in ids}

    def together(group, site):
        return [all(loc[k][i] == site for k in group) for i in range(len(rows))]

    def first(mask):
        return next((i for i, v in enumerate(mask) if v), len(rows))

    def hold(mask, seconds=1):
        return longest(mask) >= max(1, math.ceil(hz * seconds))

    def at_all(group, site, seconds=1):
        return all(hold((s == site for s in loc[k]), seconds) for k in group)

    def contact(k):
        return [i for i, s in enumerate(loc[k]) if s in {pan, other}]

    indices = {k: contact(k) for k in ids}
    checks = dict(
        identity=True,
        cold=rows[0]["off"]
        and hot[0]["C"] < 35
        and all(
            x["site"] == "prep" and x["C"] < 32 and x["brown"] < 0.001
            for x in rows[0]["parts"].values()
        ),
        deadline=(len(rows) - 1) / hz
        <= min(g["deadline_s"], spec["max_steps"] / spec["control_hz"]),
        shutdown=all(r["off"] for r in end),
        load=all(len(v) >= hz * g["min_contact_s"] for v in indices.values()),
        energy=any(x["W"] > 10 for x in hot),
        plate=all(
            r["parts"][k]["site"] == dest
            and math.dist(r["parts"][k]["xyz"], end[-1]["parts"][k]["xyz"]) < 0.007
            for k in ids
            for r in end
        ),
        intact=all(x["char"] < 0.08 for r in end for x in r["parts"].values()),
    )
    if not all(indices.values()):
        return dict(success=False, checks=checks)
    t0 = min(v[0] for v in indices.values())
    last = max(v[-1] for v in indices.values())
    checks["finish_off"] = rows[last]["off"] and (
        method == "deglaze" or all(r["off"] for r in rows[last:])
    )
    checks["exposure_limit"] = (
        max(map(len, indices.values())) <= g["max_contact_s"] * hz
    )
    last_unserved = max(
        (i for i, y in enumerate(together(ids, dest)) if not y), default=-1
    )
    lag = (last_unserved + 1 - last) / hz
    checks["delivery_window"] = 0 <= lag <= g["max_service_s"]
    checks["pan_contact"] = (
        all(any(loc[k][i] == pan for i in indices[k]) for k in ids)
        if method != "parallel"
        else True
    )
    peak = {k: max(r["parts"][k]["C"] for r in rows) for k in ids}
    checks["heated"] = min(peak.values()) >= 50
    checks["tender"] = all(x["soft"] >= 0.06 for r in end for x in r["parts"].values())
    cool = method in ("chill", "low_chill")
    checks["temperature"] = all(
        (x["C"] <= 40 if cool else x["C"] >= 39)
        for r in end
        for x in r["parts"].values()
    )
    pale = method in (
        "poach",
        "simmer",
        "coast",
        "recover",
        "skim",
        "split",
        "chill",
        "low_chill",
        "soften",
        "drain",
        "reduce",
        "glaze",
    )
    checks["color"] = all(
        (x["brown"] < 0.09 if pale else x["brown"] >= 0.002)
        for r in end
        for k, x in r["parts"].items()
        if not (method == "parallel" and k in b)
    )
    if method not in ("drain", "sweat"):
        checks["preheat"] = hot[t0]["C"] >= (70 if spec.get("liquid_ml") else 105)

    def flips(k):
        prev = 0
        cnt = 0
        for i in indices[k]:
            z = rows[i]["parts"][k]["normal"]
            if abs(z) < 0.65:
                continue
            sign = 1 if z > 0 else -1
            cnt += int(prev and sign != prev)
            prev = sign
        return cnt

    if method in (
        "flip",
        "tip",
        "scoop",
        "rotate",
        "flash",
        "carry_pan",
        "carry_plate",
        "reheat",
        "rest",
        "dress",
        "low_hot",
        "dispatch",
        "deglaze",
        "hold",
        "rack",
        "dry_wet",
        "wet_dry",
    ):
        checks["turned"] = all(
            flips(k) >= (2 if method == "rotate" else 1) for k in ids
        )
    if method in ("flip", "rotate", "reheat"):
        checks["two_faces"] = all(
            min(x["faces"]) > 0.002 for x in rows[-1]["parts"].values()
        )
    if method in (
        "stagger",
        "return",
        "nest",
        "waves",
        "alternate",
        "rack",
        "dispatch",
        "recover",
        "reheat",
    ):
        b0 = min(indices[k][0] for k in b)
        checks["lead"] = max(indices[k][0] for k in a) + 3 * hz <= b0
        if method in ("stagger", "return", "nest"):
            checks["finish_together"] = hold(together(ids, pan), 2)
            if method == "stagger":
                checks["continuous"] = all(
                    all(s == pan for s in loc[k][indices[k][0] : b0 + 1]) for k in a
                )
            else:
                checks["reserve"] = all(
                    hold((s == "prep" for s in loc[k][indices[k][0] : b0]), 1)
                    for k in a
                )
                checks["second_alone"] = hold(
                    (v and w for v, w in zip(together(a, "prep"), together(b, pan))), 2
                )
                checks["returned"] = all(indices[k][-1] > b0 for k in a)
                if method == "nest":
                    from scipy.optimize import linear_sum_assignment

                    points = rows[-1]["parts"]
                    d = [
                        [math.dist(points[k]["xyz"], points[l]["xyz"]) for k in b]
                        for l in a
                    ]
                    checks["paired"] = all(
                        d[i][j] < 0.071 for i, j in zip(*linear_sum_assignment(d))
                    )
        else:
            checks["separate"] = max(indices[k][-1] for k in a) < b0
            if method in ("rack", "alternate", "dispatch"):
                site = {"rack": "low", "alternate": "prep", "dispatch": dest}[method]
                checks["staged"] = hold(
                    (v and w for v, w in zip(together(a, site), together(b, pan))), 2
                )
            if method == "recover":
                checks["recovered"] = hot[b0]["C"] >= 78
            if method == "reheat":
                checks["chilled"] = max(x["C"] for x in rows[0]["parts"].values()) < 12
    if method == "parallel":
        checks["overlap"] = hold(
            (v and w for v, w in zip(together(a, pan), together(b, other))), 5
        )
        checks["pale_mushroom"] = all(
            r["parts"][k]["brown"] < 0.08 for r in end for k in b
        )
    if method in (
        "poach",
        "split",
        "recover",
        "simmer",
        "chill",
        "low_chill",
        "skim",
        "soften",
        "drain",
        "coast",
    ):
        wet = [i for i in range(t0, last + 1) if any(loc[k][i] == pan for k in ids)]
        set_wet = set(wet)
        steam = [
            (hot[i]["steam"] - hot[i - 1]["steam"]) * hz if i and i in set_wet else 0
            for i in range(last + 1)
        ]
        if method in ("poach", "split", "recover"):
            checks["quiet"] = max(steam) < 0.04 and max(hot[i]["C"] for i in wet) < 99
        elif method == "coast":
            checks["residual"] = last - t0 > 10 * hz and all(
                x["W"] < 1 for x in hot[t0 + 2 * hz :]
            )
        else:
            # Count full physical intervals. Steam produced before the last
            # piece enters cannot satisfy a simmer for the complete batch.
            loaded = (
                together(ids, pan)
                if method == "simmer"
                else [i in set_wet for i in range(last + 1)]
            )
            checks["post_entry_simmer"] = hold(
                (
                    loaded[i - 1] and loaded[i] and steam[i] > 0.04
                    for i in range(1, last + 1)
                ),
                5,
            )
        if method != "drain":
            checks["liquid_left"] = hot[-1]["water"] > 10
        if method == "skim":
            checks["settled"] = (
                all(x < 0.01 for x in steam[-5 * hz :]) and sum(steam) > 0.2 * hz
            )
        if method == "soften":
            checks["yields"] = min(x["soft"] for x in rows[-1]["parts"].values()) > 0.78
        if method == "drain":
            checks["cold_bath"] = hot[t0]["C"] < 35
            checks["drained"] = hot[-1]["water"] < 3 and hold(
                (
                    x["water"] < 3
                    and r["off"]
                    and all(r["parts"][k]["site"] == pan for k in ids)
                    for x, r in zip(hot, rows)
                ),
                3,
            )
            checks["lifted"] = all(
                any(s == "prep" for s in loc[k][t0:last]) for k in ids
            )
    if method in ("split", "dispatch"):
        mid = g["zones"][dest][0]
        checks["division"] = sum(
            p["xyz"][0] < mid for p in rows[-1]["parts"].values()
        ) == len(a)
    if method in ("rest", "dress", "rotate", "low_chill", "low_hot", "deglaze"):
        site = "low" if method.startswith("low_") or method == "deglaze" else "prep"
        checks["rested"] = all(
            hold((s == site for s in loc[k][indices[k][-1] + 1 :]), 5) for k in ids
        )
    if method in ("tip", "scoop", "baste", "carry_pan", "carry_plate"):
        if method == "carry_plate":
            checks["unloaded"] = all(
                hold(s == "serve" for s in loc[k][indices[k][-1] + 1 :]) for k in ids
            )
            checks["pan_stayed"] = not any(x["near"] for x in hot)
        elif method == "carry_pan":
            checks["loaded_crossing"] = hold(
                (
                    x["near"] and y and r["off"]
                    for x, y, r in zip(hot, together(ids, pan), rows)
                ),
                0.5,
            )
            checks["tip_at_pass"] = any(
                x["near"] and x["tilt"] > 0.25 for x in hot[last - 1 : last + 3]
            )
        elif method == "baste":
            checks["tilt_loaded"] = hold(
                (
                    0.035 < x["tilt"] < 0.23 and y
                    for x, y in zip(hot, together(ids, pan))
                ),
                1,
            )
        elif method == "tip":
            checks["tipped"] = all(
                any(hot[i]["tilt"] > 0.25 for i in indices[k][-hz:]) for k in ids
            )
        else:
            checks["level"] = max(x["tilt"] for x in hot) < 0.04
    if method == "crust":
        checks["asymmetry"] = all(
            max(x["faces"]) - min(x["faces"]) > 0.12 for x in end[-1]["parts"].values()
        )
    if method == "hold":
        checks["carryover"] = hold(
            (r["off"] and y for r, y in zip(rows, together(ids, pan))), 5
        )
    if method == "flash":
        checks["quick"] = hot[t0]["C"] >= 150 and (last - t0) / hz < 75
    if method == "sweat":
        checks["stages"] = all(
            hot[indices[k][0]]["C"] < 125 and max(hot[i]["C"] for i in indices[k]) > 135
            for k in ids
        )
    if method in ("braise", "vent", "reduce", "glaze", "deglaze"):
        finish = hot[-1]
        if method == "vent":
            checks["steam_then_dry"] = (
                hot[t0]["water"] > 5 and finish["water"] < 1 and finish["steam"] >= 10
            )
        elif method == "braise":
            i = first(x["water"] > 5 for x in hot)
            checks["seared_before_water"] = (
                t0 < i < last
                and min(x["brown"] for x in rows[i - 1]["parts"].values()) > 0.002
                and finish["steam"] > 2
            )
        else:
            start = last if method == "deglaze" else t0
            checks["reduced"] = (
                finish["steam"] - hot[start]["steam"] > 18
                and 1 < finish["water"] < 30
                and finish["lost"] < 1
            )
            if method == "glaze":
                checks["refill"] = any(
                    y["water"] - x["water"] > 1 and x["steam"] > 5
                    for x, y in zip(hot, hot[1:])
                )
    if method in ("wet_dry", "dry_wet"):
        checks["two_vessels"] = all(
            hold((s == other for s in loc[k]), 8)
            and loc[k].index(pan) < loc[k].index(other)
            for k in ids
        )
        checks["opposite_medium"] = all(
            any(
                r["parts"][k]["site"] == name and (r["pans"][name]["water"] > 10) == wet
                for r in rows
            )
            for k in ids
            for name, wet in ((pan, method == "wet_dry"), (other, method == "dry_wet"))
        )
    return dict(
        success=all(checks.values()),
        checks=checks,
        diagnostics=dict(
            entry_s=t0 / hz,
            last_contact_s=last / hz,
            coldest_peak_C=min(peak.values()),
            coldest_service_C=min(x["C"] for x in end[-1]["parts"].values()),
            steam_g=hot[-1]["steam"],
            count=len(ids),
            service_lag_s=lag,
            min_contact_s=min(map(len, indices.values())) / hz,
            max_contact_s=max(map(len, indices.values())) / hz,
        ),
    )
