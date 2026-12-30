"""Private numerical and identity rules for the other 17 EN26 operations.

The simulator supplies a fresh observation each control tick. A material track
exists at reset even when still bonded. Its kind and origin cannot change.
No action name, authored phase or success flag enters the verdict.
"""
import math
from collections import Counter
from .decisions import verdict
from .scale_history import History
from . import alternate_operation
from .physical import missed
from .registry import check

# The left side maps a measured stage to a phrase in the visible instructions.
# A prerequisite is required only where the physical operation depends on it.
CLAUSES = {
    "01E": dict(support="Support the bag rim", unload="unpacking", close="close the fridge",
                fold="folded bag"),
    "01M": dict(stop="Stop the inflow", rescue="Lift the mushrooms clear",
                clear="Empty debris", test="drainage test"),
    "01P": dict(wash="Wash both courgettes", trim="Trim the four ends",
                portion="cut the remaining lengths", weigh="weigh each open tub"),
    "02E": dict(peel="Peel over a scrap bowl", portion="portion the carrots",
                load="load the correct trays"),
    "03E": dict(scoop="Scoop out", trim="trim the stem", portion="cut 12 curved wedges",
                weigh="balance the trays"),
    "03M": dict(withdraw="Withdraw the rack", clean="rinse the filter",
                reseat="lock it in place", test="test spray-arm clearance"),
    "05E": dict(slice="Slice", salt="salt lightly", drain="rest over the bowl", blot="blot"),
    "05M": dict(wash="wash and invert", invert="invert the thin glasses",
                load="load both racks", wash_cycle="select the cycle"),
    "05P": dict(select="Compare the fruit", core="core and slice", portion="slice the chosen pair"),
    "07M": dict(test="Test at low power", isolate="switch off before changing vessels",
                seat="centre the second", power="confirm energy transfer"),
    "07P": dict(wash="Rinse each vegetable", trim="Trim the asparagus",
                size="size 16 carrot sticks"),
    "08E": dict(stop="Stop uncontrolled flow", protect="move the clean dishes",
                scrub="remove oil", rinse="final rinse"),
    "08P": dict(prewash="Prewash", swap="change to a clean basket", rinse="rinse again",
                cut="Use clean tools for the cuts"),
    "09E": dict(stir="Mix the soup", dip="alternate scoops", served="balance solids first",
                wash="Clean the tool"),
    "09P": dict(tare="Tare the boxes separately", pack="Portion and label",
                seal="secure three different lids", carry="carry each around the pillar"),
    "10E": dict(rotate="move older stock forward", load="load the new stock",
                close="close the door fully", retreat="retreat with the empty crate"),
    "10P": dict(retrieve="after retrieval", tare="Tare the empty boxes", wash="Wash separately",
                portion="portion into the correct compartments", weigh="weigh each order"),
}
NEEDS = {
    "01E": dict(unload="support", fold="unload"),
    "01M": dict(test="stop clear"),
    "01P": dict(portion="wash", weigh="portion"),
    "02E": dict(load="portion"),
    "03E": dict(weigh="portion"),
    "03M": dict(clean="withdraw", reseat="clean", test="reseat"),
    "05E": dict(salt="slice", drain="salt", blot="drain"),
    "05M": dict(invert="wash", wash_cycle="load"),
    "05P": dict(core="select", portion="core"),
    "07M": dict(isolate="test", seat="isolate", power="seat"),
    "07P": dict(size="trim"),
    "08E": dict(scrub="protect", rinse="scrub"),
    "08P": dict(swap="prewash", rinse="swap", cut="rinse"),
    "09E": dict(dip="stir", served="dip", wash="served"),
    "09P": dict(pack="tare", seal="pack", carry="seal"),
    "10E": dict(close="load rotate", retreat="close"),
    "10P": dict(portion="wash", weigh="tare portion"),
}


def number(x):
    check(type(x) in (int, float) and math.isfinite(x), "nonfinite physical measurement")
    return x


def native_contact(task,item):
    """Physical alternatives for native logs without a per-object force sensor."""
    if task=="08P":
        bed=item.get("bed")
        return bool(bed and abs(number(bed["base_gap_m"]))<.0008 and number(bed["wall_m"])>=-.0003
                    and number(bed["lid_m"])>0 and 0<=number(item["speed_m_s"])<.015)
    if task=="05M":
        paths=item["contacts"]
        rails=[int(p[15:]) for p in paths if p.startswith("/World/washer/p") and p[15:].isdigit()]
        if item["zone"]=="upper":return any(750<=j<=797 for j in rails)
        if item["zone"]=="lower":
            return any(702<=j<=749 for j in rails) or any(p.startswith("/World/LowerTines/") for p in paths)
        if item["zone"]=="mat":return any(p.startswith("/World/Mat/") for p in paths)
    return False


def inventory(items, groups, identities, *, reset, task=None):
    """All tracked units, including pieces outside any target zone, are required."""
    check(isinstance(items, dict), "missing inventory")
    if not reset:
        check(set(items) == set(identities), "lost or duplicated identity")
    counts = Counter()
    invalid = []
    for key, item in items.items():
        check(isinstance(key, str) and key, "empty identity")
        kind, origin, zone = (item[n] for n in ("kind","origin","zone"))
        check(all(isinstance(s,str) and s for s in (kind,origin,zone)), "missing item state")
        if reset:
            identities[key] = (kind, origin)
            choices = [g for g in groups if kind == g["kind"] and origin in g["origins"]]
            check(choices and any(g["start"] in ("-",zone) for g in choices), "invalid origin or reset zone")
        else:
            check(identities[key] == (kind,origin), "material identity changed")
        matches = [i for i,g in enumerate(groups)
                   if kind == g["kind"] and zone == g["zone"] and origin in g["origins"]]
        # A fixed socket can retain the last genuine contact pair while
        # PhysX reports sleep. No force is emitted in that state.
        sleep=item.get("sleeping_socket_step")
        if sleep is not None:
            check(task=="01E" and kind=="egg" and zone.startswith("socket_") and type(sleep) is int and sleep>0
                  and item["support_N"] is None,"invalid sleeping support")
        support = item["support_N"]
        if support is None:
            check(task in ("01E","05M","08P","09E"),"unmeasured object support")
            supported=sleep is not None or native_contact(task,item)
        else:
            supported=number(support)>0
        if not matches or not supported:
            invalid.append(key)
        else:
            check(len(matches) == 1, "ambiguous target")
            counts[matches[0]] += 1
    if reset:
        for g in groups:
            needed = sum(b["min"] for b in groups if b["kind"] == g["kind"]
                         and b["origins"] == g["origins"])
            check(sum(k == g["kind"] and o in g["origins"] for k,o in identities.values()) >= needed,
                  "reset inventory too small")
        return []
    for i,g in enumerate(groups):
        if counts[i] < g["min"] or (g["max"] is not None and counts[i] > g["max"]):
            invalid.append(g["zone"]+"."+g["kind"])
    return invalid


def additional(task, v, row, spec):
    """Relational constraints that separate one-dimensional limits cannot express."""
    if task == "03E":
        a,b = number(v["net_a_g"]),number(v["net_b_g"])
        return min(a,b) > 0 and abs(a-b) <= .1*(a+b)/2
    if task == "05E":
        return len(row["items"]) >= 16 and len(row["items"]) == v["round_count"]
    if task == "09E":
        amounts = [v[name+"_ml"] for name in "abc"]
        return max(amounts)-min(amounts) <= 10 and number(v["consecutive_same_bowl"]) == 0
    if task == "01P":
        weigh = next(x["limits"] for x in spec["ordered"] if x["stage"]=="weigh")
        on_scales=not missed(v,weigh) and number(v["min_tub_reaction_N"])>0
        return (("scale_tracks" in row or on_scales) and number(v["knife_block_N"]) > 0
                and number(v["knife_rinse_ml"]) > 0
                and number(v["min_fracture_J"]) > 0 and number(v["min_wash_ml"]) > 0)
    if task == "07P":
        return (number(v["min_cut_work_J"]) > 0 and number(v["min_peeled_fraction"]) >= 1-1e-5
                and number(v["spear_gauges"]) >= 1 and number(v["min_support_N"]) > 0)
    return True


from .soup_service import Ladling


def evaluate(contract, text, rows):
    task = contract["id"]
    spec = contract["measurements"]
    stages = {x["stage"]: x for x in spec["ordered"]}
    hz = contract["timing"]["control_hz"]
    check(hz == 20 and spec["dwell_s"] == contract["timing"]["release_s"], "clock mismatch")
    check(set(stages) == set(CLAUSES[task]), "stage mapping changed")
    ids, spans, violations = {}, {}, {}
    counts = Counter()
    last, tail = -1, 0
    substep_tail=0
    cut_evidence = set()
    if task=="09E": soup=Ladling(stages["dip"]["limits"]["ladle_ml"][0])
    errors = []
    scales=History(task,spec,hz) if task=="01P" else None
    for index,row in enumerate(rows):
        tick = row["tick"]
        check(type(tick) is int and tick == index, "reset or tick gap")
        last = tick
        v = row["values"]
        if task=="09E":
            if soup.observe(tick,v,row["items"]):
                # The cleaning interval belongs to the most recent real transfer.
                counts["wash"]=0
                spans.pop("wash",None)
            v=dict(v,consecutive_same_bowl=soup.repeats)
        if spec["groups"]:
            bad_items = inventory(row["items"], spec["groups"], ids, reset=tick==0,task=task)
        else:
            bad_items = []
        if not tick:
            check(not missed(v, spec["initial"]), "invalid reset")
            if task=="07M":
                zones=alternate_operation.Zones(v,spec,hz)
            continue
        # The two 03E scales have no net reading before a valid tare. A
        # measured overload or a moving scale cannot witness a weighing.
        waiting = task=="03E" and row.get("scale_ready",True) is False
        limits = spec["always"]
        if waiting:
            check(all(k in v for k in ("scale_error_g","net_a_g","net_b_g")),
                  "missing scale channel")
            if v["scale_error_g"] is None:
                limits = {k:b for k,b in limits.items() if k!="scale_error_g"}
        for name in missed(v, limits):
            violations.setdefault(name, tick)
        if scales:
            scales.track(row,v)
            if scales.enabled and not scales.ready:
                spans.pop("weigh",None)
        prior = set(spans)
        if task=="07M":
            off=zones.step(row,spans,violations)
        for key, stage in (() if task=="07M" else stages.items()):
            met = not (waiting and key=="weigh") and not missed(v, stage["limits"])
            if task == "05P" and key in ("core", "portion"):
                # A stroke must have transferred load while the fruit yielded.
                # Only the resulting counts and geometry must persist.
                gauge = "corer" if key == "core" else "knife"
                field = gauge + "_N"
                force = number(v[gauge + "_work_peak_N"])
                if not missed({field: force}, {field: stage["limits"][field]}):
                    cut_evidence.add(key)
                geometry = {k:b for k,b in stage["limits"].items() if k != field}
                met = key in cut_evidence and not missed(v, geometry)
            if scales and scales.enabled and key=="weigh":
                # Both per-ID samples already meet the full hold independently.
                if scales.ready and "portion" in prior:
                    spans["weigh"]=max(x["span"] for x in scales.samples.values())
                continue
            if task=="09E":
                if key=="served":
                    met=met and soup.ready_now and not soup.early and not soup.repeats and bool(soup.recipients)
                    if not met:spans.pop("served",None)
                elif key=="wash":
                    met=met and soup.last_transfer is not None and not missed(
                        dict(v,wash_ml=v["wash_ml"]-soup.wash_baseline),stage["limits"])
            if key in prior or not prior.issuperset(NEEDS[task].get(key,"").split()):
                continue
            counts[key] = counts[key]+1 if met else 0
            required = math.ceil(hz * stage["hold_s"])
            if counts[key] > required:
                spans[key] = [tick-required, tick]
        away=task=="09E" and v["rest_gap_mm"] is None
        if away:
            check(not row["rest_contact"],"rest contact without a gap reading")
        final={k:b for k,b in spec["final"].items() if k!="rest_gap_mm" or not away}
        errors = missed(v,final) + bad_items + (["rest_gap_mm"] if away else [])
        if task=="07M" and not off:
            errors.append("zone_not_off")
        if waiting or not additional(task,v,row,spec):
            errors.append("relation")
        if task in ("05M","08P") and row.get("support_N","absent") is None:
            if not all(native_contact(task,item) for item in row["items"].values()):
                errors.append("no_native_support")
            if task=="05M":
                cmd=row["command"]
                # A present drive key with a null target is genuinely disengaged.
                check(isinstance(cmd["grips"],list) and type(cmd["spin"]) is bool
                      and isinstance(cmd["drives"],dict)
                      and {"tap","washerDoor","washDial"} <= cmd["drives"].keys(),
                      "incomplete dishwasher controls")
                if cmd["grips"] or cmd["spin"] or any(v is not None for v in cmd["drives"].values()):
                    errors.append("actuator_active")
            else:
                check(isinstance(row["fixture_loads"],dict),"invalid fixture load map")
                if row["fixture_loads"]:
                    errors.append("fixture_active")
        elif task=="09P" and "commands" in row:
            check(isinstance(row["commands"],list) and type(row["unheld"]) is bool
                  and type(row["closures_attached"]) is bool, "incomplete bay controls")
            if (row["commands"] or not row["unheld"] or not row["closures_attached"]
                    or number(row["support_N"])<=0 or len(row["bay_errors_g"])!=3
                    or max(map(number,row["bay_errors_g"]))>spec["always"]["balance_error_g"][1]):
                errors.append("missing_latch_or_unassisted_bay_load")
        elif task in ("01E","09E") and row["assist_N"] is None:
            # A complete soup release packet implies assist_N=0 in the paired
            # reader. A partial or unavailable packet can legitimately use None.
            if task=="09E":
                check(row.get("unassisted_substeps")!=list(range(3*tick-2,3*tick+1)),
                      "missing assist_N on complete soup release packet")
            # An unavailable contact packet cannot witness any release.
            errors.append("no_release_packet")
        elif scales and scales.enabled:
            if not scales.ready:errors.append("not_weighed_since_change")
            # A valid stored measurement is no excuse for a currently wrong pan reading.
            for s,key in zip("ab",scales.keys):
                name="net_"+s+"_g"
                if row["scale_tracks"][key]["pad_N"]>0 and missed(v,{name:scales.limits[name]}):
                    errors.append(name)
            if not scales.supported or number(row["assist_N"])!=0:errors.append("unsupported_or_held")
        elif number(row["assist_N"]) != 0 or number(row["support_N"]) <= 0:
            errors.append("unsupported_or_held")
        tail = 0 if errors else tail+1
        if task=="09E":
            # A completed control can cover the entire preceding 50 ms only
            # when all three native physics steps also prove free support.
            substep_tail=(substep_tail+1 if not errors and
                          row.get("unassisted_substeps")==list(range(3*tick-2,3*tick+1)) else 0)
    check(last >= 0, "no reset")
    if task=="01E" and errors==["no_release_packet"]:
        raise ValueError("unobserved terminal release")
    elapsed=max(0,tail-1,substep_tail)/hz
    released = elapsed>=spec["dwell_s"] and not violations
    facts = {key:key in spans for key in stages}
    witnesses = {"stage_"+key:present for key,present in facts.items()}
    witnesses["released"] = released
    decision = verdict(text, {"goal":text["goal"], **CLAUSES[task]},
                       {"goal":released, **facts}, witnesses)
    decision.update(steps=last, spans=spans, release_s=elapsed,
                    violations=violations, final_errors=errors)
    if task=="07M":
        decision["zone_spans"]=zones.by_zone
    if scales and scales.enabled:decision["scale_history"]=scales.summary()
    return decision
