"""Private numerical and identity rules for the other 17 EN26 operations.

The simulator supplies a fresh observation each control tick. A material track
exists at reset even when still bonded. Its kind and origin cannot change.
No action name, authored phase or success flag enters the verdict.
"""
import math
from collections import Counter
from .decisions import verdict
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


def inventory(items, groups, identities, *, reset):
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
        support = number(item["support_N"])
        if not matches or support <= 0:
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
        return (not missed(v, weigh) and number(v["knife_block_N"]) > 0
                and number(v["knife_rinse_ml"]) > 0 and number(v["min_tub_reaction_N"]) > 0
                and number(v["min_fracture_J"]) > 0 and number(v["min_wash_ml"]) > 0)
    if task == "07P":
        return (number(v["min_cut_work_J"]) > 0 and number(v["min_peeled_fraction"]) >= 1-1e-5
                and number(v["spear_gauges"]) >= 1 and number(v["min_support_N"]) > 0)
    return True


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
    errors = []
    for index,row in enumerate(rows):
        tick = row["tick"]
        check(type(tick) is int and tick == index, "reset or tick gap")
        last = tick
        v = row["values"]
        if spec["groups"]:
            bad_items = inventory(row["items"], spec["groups"], ids, reset=tick==0)
        else:
            bad_items = []
        if not tick:
            check(not missed(v, spec["initial"]), "invalid reset")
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
        prior = set(spans)
        for key, stage in stages.items():
            met = not (waiting and key=="weigh") and not missed(v, stage["limits"])
            if key in prior or not prior.issuperset(NEEDS[task].get(key,"").split()):
                continue
            counts[key] = counts[key]+1 if met else 0
            required = math.ceil(hz * stage["hold_s"])
            if counts[key] > required:
                spans[key] = [tick-required, tick]
        errors = missed(v, spec["final"]) + bad_items
        if waiting or not additional(task,v,row,spec):
            errors.append("relation")
        if number(row["assist_N"]) != 0 or number(row["support_N"]) <= 0:
            errors.append("unsupported_or_held")
        tail = 0 if errors else tail+1
    check(last >= 0, "no reset")
    released = tail > math.ceil(hz*spec["dwell_s"]) and not violations
    facts = {key:key in spans for key in stages}
    witnesses = {"stage_"+key:present for key,present in facts.items()}
    witnesses["released"] = released
    decision = verdict(text, {"goal":text["goal"], **CLAUSES[task]},
                       {"goal":released, **facts}, witnesses)
    decision.update(steps=last, spans=spans, release_s=max(0,tail-1)/hz,
                    violations=violations, final_errors=errors)
    return decision
