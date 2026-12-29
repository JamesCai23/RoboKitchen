"""Ordered physical witnesses from native EN26 control telemetry, independent of policy labels."""
import json
import math
from collections import Counter

if __package__:
    from .registry import check
    from .metrics import progress
else:
    from registry import check
    from metrics import progress

STREAMS = dict.fromkeys("02P 03P 04P 06E 07E 08M 09M 10M".split(), "physics")
STREAMS.update({"02M": "ticks", "04M": "ticks", "06M": "ticks", "04E": "state", "06P": "trajectory"})


def measurements(task, u):
    v = u.get("values", u.get("readings", u))
    if task == "04P":
        # Before a tare, zero net mass is not an observation. None cannot witness a stage.
        return dict(v)
    if task != "06P":
        return v
    groups = list(u["groups"].values())
    return dict(v, joined_cuts=u["joined"], spilled_pieces=u["spilled"],
                bowls_on_tray=len(u["seated"]), bay_a_offset_mm=u["bay_offset_mm"][0],
                bay_b_offset_mm=u["bay_offset_mm"][1],
                floret_count=sum(len(g["floret"]) for g in groups),
                coin_count=sum(len(g["coin"]) for g in groups))


def free_and_placed(task, u, v):
    """End-of-trace identity/support checks supplement the contract's numerical limits."""
    if task in {"02M", "02P"}:
        return not u["command"]
    if task == "03P":
        return (not u["assisted"] and len(u["supported"]) == 16 and all(u["supported"])
                and u["boxes"] == [0]*8+[1]*8)
    if task == "04E":
        zones = u["zones"]
        return (not u["fixture_ids"] and len(zones) == 2
                and all(len(pair) == 2 and all(pair) for pair in zones)
                and all(sorted(s for pair in zones for s in pair[i]) == [color+str(j) for j in range(8)]
                        for i, color in enumerate(("red", "yellow"))))
    if task == "04M":
        return not u["command"] and v["rack_items"] == len(v["fit"]) == 4 and all(v["fit"])
    if task == "04P":
        boxes = [u["contents"]["Box"+letter] for letter in "AB"]
        ids = boxes[0]+boxes[1]
        # Trace contamination is bounded separately by the contract's cross_lot_g.
        return (not u["goals"] and not u["press_N"] and all(boxes) and len(set(ids)) == len(ids)
                and all(u["tissue_origin_g"][key][i] > u["tissue_origin_g"][key][1-i] >= 0
                        for i, box in enumerate(boxes) for key in box))
    if task == "06E":
        return (not any(u["load_N"]) and not u["break_events"]
                and Counter(u["zones"]) == {"plate_a": 3, "plate_b": 3})
    if task == "06M":
        return (u["command"] == [0, 0] and u["support"] == ["/World/Rust80", "/World/Jade52"]
                and len(u["release"]) == 2 and all(type(t) is int and 0 <= t <= u["tick"] for t in u["release"]))
    if task == "06P":
        groups = [u["groups"][s] for s in ("bowl_a", "bowl_b")]
        names = [key for g in groups for kind in ("coin", "floret") for key in g[kind]]
        pairs = sorted((len(g["coin"]), len(g["floret"])) for g in groups)
        return (not u["grips"] and len(names) == len(set(names)) and min(map(min, pairs)) >= 6
                and pairs[0][1] == 2*pairs[0][0] and pairs[1][0] == 2*pairs[1][1]
                and all(x.startswith(("cucumber1_coin","cucumber2_coin")) for g in groups for x in g["coin"])
                and all(x.startswith(("head1_floret","head2_floret")) for g in groups for x in g["floret"]))
    if task == "07E":
        return (not u["command"] and u["seals"] == [True, True]
                and sorted(u["cup_occupancy"].values()) == ["Egg"+str(i) for i in range(1, 7)])
    if task == "08M":
        return not u["assisted"]
    if task == "09M":
        return (not u["command"] and v["grip_N"] == 0
                and set(v["levels"]) == {"level_a", "level_b"} and len(v["levels"]) == 2)
    if task == "10M":
        return u["cmd"] == {"goals": {}, "door": None, "dial": None} and v["grip_N"] == 0
    raise ValueError(task)


def missed(v, limits, *, scale=False):
    failures = []
    for key, (lo, hi) in limits.items():
        x = v[key]
        if scale and x is None and key in {"tare_a_g", "tare_b_g", "net_a_g", "net_b_g"}:
            failures.append(key)
            continue
        check(type(x) in (int, float) and math.isfinite(x), f"missing numeric value {key}={x}")
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            failures.append(key)
    return failures


def scan(task, frames, rules, hz=20):
    """Process continuous control ticks only. This never supplies an episode success verdict."""
    stages = rules["ordered"]
    holds = [math.ceil(x["hold_s"]*hz) for x in stages]
    counts = [0]*len(stages)
    spans, unsafe = {}, {}
    dwell = math.ceil(rules["dwell_s"]*hz)
    last, first, tail = None, None, 0
    for u in frames:
        t = u["tick"]
        check(type(t) is int and (t in (0, 1) if last is None else t == last+1), f"tick gap {last} -> {t}")
        if first is None:
            first = t
        last = t
        v = measurements(task, u)
        for name in missed(v, rules["always"]):
            unsafe.setdefault(name, t)
        active = len(spans)
        for i, spec in enumerate(stages):
            passed = not missed(v, spec["limits"], scale=task == "04P")
            if i == active:
                counts[i] = counts[i]+1 if passed else 0
                if counts[i] >= holds[i]:
                    spans["stage_"+spec["stage"]] = [t-holds[i]+1, t]
        errors = missed(v, rules["final"], scale=task == "04P")
        if not errors and not free_and_placed(task, u, v):
            errors.append("release_or_placement")
        tail = 0 if errors else tail+1
    check(last is not None, "empty trace")
    evidence = {"stage_"+s["stage"]: "stage_"+s["stage"] in spans for s in stages}
    evidence["released"] = tail >= dwell and not unsafe
    return dict(progress=progress(task, evidence), witnesses=evidence, spans=spans, first_tick=first,
                last_tick=last, tail_ticks=tail, dwell_ticks=dwell, violations=unsafe, last_errors=errors)


def replay(task, path, rules):
    with path.open("rb") as stream:
        return scan(task, (json.loads(row) for row in stream), rules)
