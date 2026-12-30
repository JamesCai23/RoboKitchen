"""Deterministic operation verdicts from trusted per-tick measurements.

No policy labels or recipe-video similarities are inputs. Dependencies describe
physical prerequisites. The written action map is distinct from Progress.
"""
import math
from collections import Counter
from .decisions import verdict
from .scale_history import History
from . import alternate_operation
from .physical import measurements, missed, free_and_placed
from .registry import check
from .spinner import Spinner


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
    "10M": {"unload": ("clear",), "vent": ("unload",), "warm": ("vent",)},
}


# Only these native release fields have a fixed non-null representation.
# 02P instead uses a null command for a disengaged controller.
_FREE_FIELDS = {
    "02M": (("command", dict),), "03P": (("assisted", bool),),
    "04E": (("fixture_ids", list),), "04M": (("command", dict),),
    "04P": (("goals", dict), ("press_N", dict)), "06E": (("break_events", list),),
    "06P": (("grips", dict),), "07E": (("command", dict),),
    "08M": (("assisted", list),), "09M": (("command", dict),),
    "10M": (("cmd", dict),),
}


def _terminal(task, row, values):
    for key, expected in _FREE_FIELDS.get(task, ()):
        check(isinstance(row[key], expected), "invalid release channel "+task+"."+key)
    if task == "10M":
        cmd = row["cmd"]
        check(isinstance(cmd["goals"], dict) and "door" in cmd and "dial" in cmd,
              "incomplete oven controls")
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
    opened, opened_loaded = set(), set()
    empty_heat_observed = False
    loaded = set()
    vessel_heat = None
    last_outgoing = None
    tail = 0
    last = -1
    failures = []
    scales=History(task,rules,hz) if task=="04P" else None
    rack_mode=previous_pair=None
    unknown_seat=0
    for expected, row in enumerate(rows):
        tick = row["tick"]
        check(type(tick) is int and tick == expected, "missing reset or non-contiguous ticks")
        last = tick
        if task == "04E":
            # Each fruit has two opposed opening seams among 12 bridges.
            # The native knife reading is the 240 Hz peak of this control.
            v = measurements(task, row)
            live = v["bridges_live"]
            check(len(live) == 24 and all(type(x) is bool for x in live), "missing pepper bridges")
            now = {c for c in (0, 1) if not live[12*c] and not live[12*c+4]}
            check(opened <= now and v["opened_lobes"] == 2*len(now), "inconsistent pepper opening")
            limit = stages["open"]["limits"]["knife_N"]
            if not missed(v, {"knife_N": limit}):
                opened_loaded.update(now - opened)
            opened = now
        if tick == 0:
            start = row.get("values",row.get("readings",row))
            check(not missed(start,rules["initial"]), "invalid initial state")
            if task == "06M":
                from .vessel_heat import VesselHeat
                vessel_heat = VesselHeat(row, start, rules, hz)
            if task == "03P":
                rotation = Spinner(start,stages["drain"])
            continue
        values = measurements(task,row)
        violations_now = missed(values, rules["always"])
        if task == "08M":
            # water05 counts missed jets and draining a measure as discarded.
            # The protected inventory is water already delivered to the pots.
            removed = sum(max(0., _finite(start[f"pot_{k}_ml"]) +
                              _finite(values[f"transfer_{k}_ml"]) - _finite(values[f"pot_{k}_ml"]))
                          for k in "ab")
            limit = rules["always"]["discarded_ml"][1]
            violations_now = [k for k in violations_now if k != "discarded_ml"]
            if removed > limit:
                violations_now.append("pot_water_removed_ml")
        for key in violations_now:
            violations.setdefault(key,tick)
        if task == "06E":
            check(len(row["load_N"]) == len(row["underlap_mm"]) == 6, "six tortilla tracks required")
            for i,(load,under) in enumerate(zip(row["load_N"], row["underlap_mm"])):
                if (_finite(load) >= stages["loaded_lift"]["limits"]["blade_load_N"][0]
                        and _finite(under) >= stages["edge_under"]["limits"]["edge_under_mm"][0]):
                    loaded.add(i)
        if task == "06M":
            vessel_heat.update(row, values)
            check(len(row["support"]) == len(row["release"]) == len(row["command"]) == 2,
                  "incomplete vessel tracking")
        if task == "09M":
            dial_on = _finite(values["dial_deg"]) >= 3
            # Preheating must actually put heat into an empty oven after seating.
            # An enabled thermostat can taper to zero at the target temperature.
            if "seat" in spans and not values["trays_inside"] and dial_on:
                empty_heat_observed |= _finite(values["heater_W"]) > 0
            hands = values["hand_load_N"]
            check(len(hands) == len(values["levels"]) == 2, "missing tray tracks")
            for i, (pair, level) in enumerate(zip(hands, values["levels"])):
                check(len(pair) == 2, "missing grip forces")
                force = sum(_finite(x) for x in pair)
                if ("preheat" in spans and level in ("level_a", "level_b")
                        and force >= stages["second"]["limits"]["grip_N"][0]):
                    loaded.add(i)
        if task == "03P":
            rotation.observe(values,spans)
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
        if scales:
            scales.track(row,values)
            if scales.enabled and not scales.ready:
                spans.pop("portion",None)
        prior = set(spans)
        for key, stage in stages.items():
            limits = stage["limits"]
            if task == "03P" and key == "second" and first_lot == "b":
                limits = dict(limits)
                limits["a_in_basket"] = limits.pop("b_in_basket")
            ok = not missed(values, limits, scale=task=="04P")
            if task == "06M":
                ok = vessel_heat.heavy_heating(limits) if key == "heat" else vessel_heat.energy(limits)
            if task == "04E" and key == "open":
                stable = {k:b for k,b in limits.items() if k != "knife_N"}
                ok = len(opened_loaded) == 2 and not missed(values, stable)
            if scales and scales.enabled and key=="portion":
                if scales.ready and "tare" in prior:
                    spans["portion"]=max(x["span"] for x in scales.samples.values())
                continue
            if task == "03P" and key == "first":
                continue
            if task == "09M" and key == "preheat":
                thermal = {name: band for name, band in limits.items() if name != "heater_W"}
                ok = empty_heat_observed and dial_on and not missed(values, thermal)
            if task == "10M" and key == "vent":
                # An open door can vent above the demonstration angle. Require
                # direct flow and outward vapor evidence for this extra route.
                if values["door_deg"] > limits["door_deg"][1]:
                    probe = {name: band for name, band in limits.items() if name != "door_deg"}
                    ok = (not missed(values, probe) and "unload" in prior
                          and _finite(row["flow_m3_s"]) > 0 and last_outgoing is not None
                          and _finite(row["vapor_out_kg"]) > last_outgoing)
                last_outgoing = _finite(row["vapor_out_kg"]) if "vapor_out_kg" in row else None
            if task == "09M" and key == "recover":
                ok = ok and values["trays_inside"] == 2 and values["dial_deg"] >= 3
            if task == "03P" and key == "drain":
                ok = rotation.drained(0)
            if key in spans or not prior.issuperset(dependencies.get(key, ())):
                continue
            counts[key] = counts[key]+1 if ok else 0
            if counts[key] >= holds[key]:
                spans[key] = [tick-holds[key]+1, tick]
        if task == "03P" and "second" in spans:
            ok = rotation.drained(1)
            counts["drain_again"] = counts["drain_again"]+1 if ok else 0
            if counts["drain_again"] >= holds["drain"]:
                spans.setdefault("drain_again", [tick-holds["drain"]+1, tick])
        failures = missed(values,rules["final"],scale=task=="04P")
        if task=="03P" and not rotation.off_and_clear:
            failures.append("outer_bowl_not_empty")
        if task=="02M":
            dense="rack_steps" in row
            if rack_mode is None:rack_mode=dense
            check(dense==rack_mode,"mixed rack telemetry")
            pair=alternate_operation.rack_pair(row,values,rules["final"])
            free=not failures or set(failures)<={"jug_slot_mm","funnel_slot_mm"}
            unknown_seat=unknown_seat+1 if free and pair=="unknown" and not row["command"] else 0
            if pair in ("original","reversed"):
                failures=[k for k in failures if k not in ("jug_slot_mm","funnel_slot_mm")]
            elif not failures:
                failures.append("no_saddle_support")
            if pair!=previous_pair:tail=0
            previous_pair=pair
        if scales and scales.enabled:
            if not scales.ready:failures.append("not_weighed_since_change")
            if not scales.supported:failures.append("missing_box_support")
            if scales.ready:
                # A pan that no longer supports this sealed box measures something else.
                for s,key in zip("ab",scales.keys):
                    net="net_"+s+"_g"
                    if row["scale_tracks"][key]["pad_N"]<=0 and net in failures:
                        failures.remove(net)
        if not failures and not _terminal(task,row,values):
            failures.append("release_or_placement")
        tail = 0 if failures else tail+1

    check(last >= 0,"no reset")
    # N measured time intervals require N+1 samples. A final instantaneous
    # reading at the end of a tick cannot certify the preceding interval.
    if task=="02M" and unknown_seat>=dwell+1 and not violations and all(s in spans for s in stages):
        raise ValueError("unknown saddle assignment requires rack_steps")
    released = tail >= dwell+1 and not violations
    witnesses = {"stage_"+key: key in spans for key in stages}
    witnesses["released"] = released
    checks = {name:name in spans for name in BINDINGS[task]}
    if task == "06E":
        checks["each_lift"] = len(loaded) == 6
    if task == "06M":
        # A hot pan may reach the target on residual heat alone.
        checks["heating"] = vessel_heat.heated()
        checks["off"] = last > 0 and all(values[k] == 0 for k in ("heavy_W","light_W"))
        checks["trivets"] = last > 0 and row["support"] == ["/World/Rust80","/World/Jade52"]
    if task == "09M":
        checks["load_gripped"] = loaded == {0, 1}
    decision = verdict(text, {"goal":text["goal"], **BINDINGS[task]},
                       {"goal":released, **checks}, witnesses)
    decision.update(steps=last, spans=spans, release_samples=tail,
                    release_s=max(0,tail-1)/hz, violations=violations, final_errors=failures)
    if scales and scales.enabled:decision["scale_history"]=scales.summary()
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
