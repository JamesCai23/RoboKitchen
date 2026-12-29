"""Deterministic operation verdicts from trusted per-tick measurements.

No policy labels or recipe-video similarities are inputs. Dependencies describe
physical prerequisites. The written action map is distinct from Progress.
"""
import math
from collections import Counter
from .decisions import verdict
from .physical import measurements, missed, free_and_placed
from .registry import check


# Each clause names only an instruction that the policy actually saw. The
# individual conditions below use the numerical limits of the matched task.
BINDINGS = {
    "02M": {"remove": "Take the screen out", "brush": "brush it over the waste cup",
            "rinse": "rinse the jug", "flow": "test the flow"},
    "02P": {"measure": "Measure 300 mL into pot A and 425 mL into pot B",
            "fill": "Measure 300 mL into pot A and 425 mL into pot B",
            "assemble": "seat the lids"},
    "03P": {"wash": "wash the leaves", "first": "Spin the first batch",
            "drain": "drain the outer bowl", "second": "Repeat with the other batch",
            "drain_again": "Repeat with the other batch"},
    "04E": {"open": "Open each pepper", "clean": "separate the stem, ribs and seeds",
            "slice": "slice along the lobes"},
    "04M": {"decant": "Decant over a receiver", "scrape": "scrape into the caddy",
            "load": "stow all four items"},
    "04P": {"tare": "tare each empty box", "portion": "portion on a dedicated mat",
            "seal": "Seal and label the samples", "clean": "clean the contact area"},
    "06E": {"each_lift": "Slide the thin edge under each tortilla", "served": "serve three intact tortillas per plate",
            "scrape": "Scrape crumbs", "clean": "clean the blade and rest"},
    "06M": {"heating": "choose start times and power separately",
            "off": "switch both zones off", "trivets": "transfer each vessel to its trivet"},
    "06P": {"portion": "Cut at least eighteen florets and eighteen coins",
            "balance": "balance the tray", "carry": "carry it across the aisle"},
    "07E": {"isolate": "Remove the leak source", "stage": "stage the dry items separately",
            "remove": "contain the spillage", "wash": "washing the shelf",
            "install": "Seat both rails"},
    "08M": {"measure": "Measure the deficits", "carry": "carry the water to the pots",
            "transfer": "pour and recheck", "wipe": "wipe the route dry"},
    "09M": {"seat": "Seat both rails while the oven is cold", "preheat": "Preheat",
            "load_gripped": "Use grips to load the trays on separate levels",
            "recover": "allow both readings to return to range"},
    "10M": {"clear": "Move the damp pad aside", "unload": "With grips, place the meal on a dry pad",
            "vent": "Vent to 50% humidity or less", "warm": "warm the serving tray"},
}
# Unrelated preparation can occur in either order. The only edges are the
# prerequisites used in the physical tests. The order of the two leaf lots
# can be reversed, and the two oven trays can enter together.
AFTER = {
    "02M": {"brush": ("remove",), "flow": ("brush", "rinse")},
    "02P": {"fill": ("measure",), "assemble": ("fill",)},
    "03P": {"first": ("wash",), "drain": ("first",), "second": ("drain",)},
    "04E": {"slice": ("open",)},
    "04M": {"load": ("decant","scrape")},
    "04P": {"portion": ("tare",), "seal": ("portion",), "clean": ("portion",)},
    "06E": {"loaded_lift": ("edge_under",), "served": ("loaded_lift",),
            "scrape": ("served",), "clean": ("served",)},
    "06M": {"energy": ("heat",)},
    "06P": {"carry": ("portion","balance")},
    "07E": {"remove": ("isolate","stage"), "wash": ("remove",), "install": ("wash",)},
    "08M": {"carry": ("measure",), "transfer": ("carry",), "wipe": ("transfer",)},
    "09M": {"preheat": ("seat",), "first": ("preheat",), "second": ("preheat",),
            "recover": ("second",)},
    "10M": {"unload": ("clear",), "warm": ("unload",)},
}


def _terminal(task, row, values):
    if task == "03P":
        return (not row["assisted"] and len(row["supported"]) == 16 and all(row["supported"])
                and Counter(row["boxes"]) == {0: 8, 1: 8})
    if task == "09M":
        # The thermostat can cut power while the oven switch is still on.
        return _finite(values["dial_deg"]) < 3 and free_and_placed(task, row, values)
    if task == "04E":
        zones = row["zones"]
        return (not row["fixture_ids"] and len(zones) == 2 and
                all(len(pair) == 2 and len(pair[0]) == len(pair[1]) > 0 for pair in zones) and
                all(sorted(s for pair in zones for s in pair[i]) == [color+str(j) for j in range(8)]
                    for i, color in enumerate(("red","yellow"))))
    return free_and_placed(task, row, values)


def _finite(value):
    check(type(value) in (int, float) and math.isfinite(value), "missing physical scalar")
    return value


def _score(task, contract, text, rows):
    rules = contract["measurements"]
    hz = contract["timing"]["control_hz"]
    check(hz == 20 and rules["dwell_s"] == contract["timing"]["release_s"], "clock mismatch")
    dwell = math.ceil(hz * rules["dwell_s"])
    stages = {s["stage"]: s for s in rules["ordered"]}
    holds = {k: 1 + math.ceil(s["hold_s"]*hz) for k,s in stages.items()}
    dependencies = AFTER[task]
    counts = Counter()
    spans, violations = {}, {}
    first_lot = None
    before_second_drain = None
    loaded = set()
    first_heat = [None,None]
    tail = 0
    last = -1
    failures = []
    for expected, row in enumerate(rows):
        tick = row["tick"]
        check(type(tick) is int and tick == expected, "missing reset or non-contiguous ticks")
        last = tick
        if tick == 0:
            start = row.get("values",row.get("readings",row))
            check(not missed(start,rules["initial"]), "invalid initial state")
            continue
        values = measurements(task,row)
        for key in missed(values, rules["always"]):
            violations.setdefault(key,tick)
        if task == "06E":
            check(len(row["load_N"]) == len(row["underlap_mm"]) == 6, "six tortilla tracks required")
            for i,(load,under) in enumerate(zip(row["load_N"], row["underlap_mm"])):
                if (_finite(load) >= stages["loaded_lift"]["limits"]["blade_load_N"][0]
                        and _finite(under) >= stages["edge_under"]["limits"]["edge_under_mm"][0]):
                    loaded.add(i)
        if task == "06M":
            for i, vessel in enumerate(("heavy","light")):
                if _finite(values[vessel+"_W"]) > 0 and first_heat[i] is None:
                    first_heat[i] = tick
            check(len(row["support"]) == len(row["release"]) == len(row["command"]) == 2,
                  "incomplete vessel tracking")
        if task == "09M":
            _finite(values["dial_deg"])
            hands = values["hand_load_N"]
            check(len(hands) == len(values["levels"]) == 2, "missing tray tracks")
            for i, (pair, level) in enumerate(zip(hands, values["levels"])):
                check(len(pair) == 2, "missing grip forces")
                force = sum(_finite(x) for x in pair)
                if ("preheat" in spans and level in ("level_a", "level_b")
                        and force >= stages["second"]["limits"]["grip_N"][0]):
                    loaded.add(i)
        if task == "03P" and "first" not in spans:
            # Detect the first successful spin by its physical lot, without
            # tying it to the left or right basket order in a demonstration.
            for lot in ("a","b"):
                limits = dict(stages["first"]["limits"])
                limits[lot+"_in_basket"] = limits.pop("a_in_basket")
                passed = not missed(values, limits)
                counts[lot] = counts[lot]+1 if passed and "wash" in spans else 0
                if counts[lot] >= holds["first"]:
                    first_lot = lot
                    spans["first"] = [tick-holds["first"]+1, tick]
                    break
        # All checks for this tick see only prerequisites established earlier.
        prior = set(spans)
        for key, stage in stages.items():
            limits = stage["limits"]
            if task == "03P" and key == "second" and first_lot == "b":
                limits = dict(limits)
                limits["a_in_basket"] = limits.pop("b_in_basket")
            ok = not missed(values, limits, scale=task=="04P")
            if task == "03P" and key == "first":
                continue
            if task == "09M" and key == "recover":
                ok = ok and values["trays_inside"] == 2 and values["dial_deg"] >= 3
            if task == "03P" and key == "drain":
                ok = ok and values["basket_count"] == 0
            if key in spans or not prior.issuperset(dependencies.get(key, ())):
                continue
            counts[key] = counts[key]+1 if ok else 0
            if counts[key] >= holds[key]:
                spans[key] = [tick-holds[key]+1, tick]
        if task == "03P" and "second" in spans:
            if before_second_drain is None:
                before_second_drain = values["drained_ml"]
            drained = dict(values, drained_ml=values["drained_ml"]-before_second_drain)
            ok = values["basket_count"] == 0 and not missed(drained, stages["drain"]["limits"])
            counts["drain_again"] = counts["drain_again"]+1 if ok else 0
            if counts["drain_again"] >= holds["drain"]:
                spans.setdefault("drain_again", [tick-holds["drain"]+1, tick])
        failures = missed(values,rules["final"],scale=task=="04P")
        if not failures and not _terminal(task,row,values):
            failures.append("release_or_placement")
        tail = 0 if failures else tail+1

    check(last >= 0,"no reset")
    # N measured time intervals require N+1 samples. A final instantaneous
    # reading at the end of a tick cannot certify the preceding interval.
    released = tail >= dwell+1 and not violations
    witnesses = {"stage_"+key: key in spans for key in stages}
    witnesses["released"] = released
    checks = {name:name in spans for name in BINDINGS[task]}
    if task == "06E":
        checks["each_lift"] = len(loaded) == 6
    if task == "06M":
        # A hot pan may reach the target on residual heat alone.
        checks["heating"] = all(t is not None or start[k] >= rules["final"][k][0]
                                for t,k in zip(first_heat, ("heavy_C", "light_C")))
        checks["off"] = last > 0 and all(values[k] == 0 for k in ("heavy_W","light_W"))
        checks["trivets"] = last > 0 and row["support"] == ["/World/Rust80","/World/Jade52"]
    if task == "09M":
        checks["load_gripped"] = loaded == {0, 1}
    decision = verdict(text, {"goal":text["goal"], **BINDINGS[task]},
                       {"goal":released, **checks}, witnesses)
    decision.update(steps=last, spans=spans, release_samples=tail,
                    release_s=max(0,tail-1)/hz, violations=violations, final_errors=failures)
    return decision


def assess(contract, text, rows):
    """Score a trusted trace, preserving the reason if scoring is impossible."""
    task = contract["id"]
    if task not in BINDINGS:
        return dict(status="unmapped", decision=None)
    try:
        decision = _score(task, contract, text, rows)
    except (KeyError, ValueError, IndexError, TypeError, OverflowError) as exc:
        return dict(status="missing_or_invalid", decision=None, reason=str(exc))
    return dict(status="measured", decision=decision)


def bind(preparation):
    """Session.run callback. measure(env) must supply {'physical': native_observation}."""
    contract = preparation.evaluation_contract()
    check(contract["id"] in BINDINGS, "operation has no bound instrument")
    last = {}

    def judge(record, rows):
        check((record["task_id"],record["revision"]) == (contract["id"], preparation.row["revision"]),
              "judge revision mismatch")
        def measurements_from_host():
            for entry in rows:
                raw=entry["physical"]
                check("tick" not in raw or raw["tick"]==entry["tick"],"host/physics clock disagreement")
                yield dict(raw, tick=entry["tick"])
        last.clear()
        last.update(assess(contract, preparation.text, measurements_from_host()))
        return last["decision"]
    judge.report = last
    return judge
