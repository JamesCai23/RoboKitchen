"""Unified EN26 trusted-host judge. Declared rules are distinct from trace coverage."""
from math import ceil
from . import operation_judge, inventory_judge, crepe_judge
from .decisions import verdict
from .inventory_judge import number
from .physical import missed
from .recipe_rules import RULES
from .registry import check, config

TASKS = (set(RULES) | {"07C1"} | set(inventory_judge.CLAUSES) | set(operation_judge.BINDINGS))

# Track primary portions, never garnishes. A row for a portion can identify
# a composite (e.g. a sliced steak or a four-layer sandwich).
PORTIONS = {
    "01C1":1,"01C2":4,"01C3":14,"01C5":4,
    "02C1":4,"02C2":2,"02C3":4,"02C4":2,"02C5":1,
    "03C1":8,"03C2":1,"03C3":2,"03C4":4,"03C5":4,
    "04C1":4,"04C2":6,"04C3":6,"04C4":4,"04C5":2,
    "05C1":8,"05C2":6,"05C3":4,"05C4":2,"05C5":4,
    "06C1":2,"06C2":12,"06C3":4,"06C5":1,
    "07C2":8,"07C3":4,"07C4":2,"07C5":13,
    "08C1":4,"08C2":12,"08C3":4,"08C4":4,"08C5":2,
    "09C1":2,"09C2":30,"09C3":2,"09C4":4,
    "10C1":4,"10C2":8,"10C3":4,"10C4":4,"10C5":8
}


def specification(task):
    """Return the pilot channel bounds for a recipe. Host-only."""
    names=config(task)["progress_milestones"]
    check(len(names)==len(RULES[task]),"recipe milestone mismatch")
    return {name:{"phrase":phrase, "limits":dict((field,(lo,hi)) for field,lo,hi in limits)}
            for name,(phrase,limits) in zip(names,RULES[task])}


def doses(text, ledger):
    """Amounts expressed in each recipe unit. The host measures use and remainder."""
    recipe = {x["name"]:x for x in text["ingredients"]}
    check(set(ledger)==set(recipe), "incomplete ingredient ledger")
    unused = []
    for name,ingredient in recipe.items():
        lot = ledger[name]
        amount = ingredient["quantity"]
        check(lot["unit"]==ingredient["unit"], "incorrect ingredient unit")
        issued, used, left = [number(lot[key]) for key in ("issued","used","remaining")]
        tolerance = max(1e-6, amount*1e-5)
        check(abs(issued-amount)<=tolerance and min(used,left)>=0
              and abs(used+left-issued)<=tolerance, "unbalanced ingredient ledger: "+name)
        if not used:
            unused.append(name)
    return unused


def shrimp(tick, tracks, first, prior, timing):
    """Identity-level corroboration of 01C3. Do not infer turning from color."""
    check(len(tracks)==14 and set(tracks)==first,"missing shrimp history")
    plated = 0
    for key,p in tracks.items():
        a,b = number(p["face_a_s"]),number(p["face_b_s"])
        raw = number(p["raw_marination_s"])
        old = prior.get(key,(0.,0.,0.))
        check(min(a,b,raw)>=0 and all(-1e-7<=y-x<=.050001 for x,y in zip(old,(a,b,raw))),
              "invalid per-animal contact clock")
        prior[key]=(a,b,raw)
        if not tick:
            check(a==b==raw==0 and number(p["vein_g"])>0 and number(p["sear_mm2"])==0
                  and number(p["opacity_gain"])==0 and number(p["flour_g"])==0, "non-raw shrimp")
        if a+b>0 and key not in timing:
            timing[key]=raw>=600-1e-6 and number(p["flour_g"])>0 and number(p["vein_g"])==0
        if (timing.get(key,False) and min(a,b)>0 and 60-1e-6<=a+b<=120+1e-6
                and number(p["inversions"])>=1 and number(p["sear_mm2"])>0
                and number(p["opacity_gain"])>0 and number(p["support_on_plate_N"])>0):
            plated+=1
    return plated


def recipe(contract, text, rows):
    task = contract["id"]
    stages = specification(task)
    hz = contract["timing"]["control_hz"]
    check(hz==20 and contract["checkpoints"][-1]["id"]=="served","invalid recipe timing or goal")
    start = contract["checkpoints"][0]["limits"]
    final = contract["checkpoints"][-1]["limits"]
    facts = {k:False for k in stages}
    clauses = {k:s["phrase"] for k,s in stages.items()}
    spans, previous, timing = {},{},{}
    total, tail = -1, 0
    prev_ids = None
    problems = []
    # Only the shrimp recipe has a staged sequence of individual heat/contact
    # events. Garlic and oil can be prepared during the marinade.
    needs = {"marinade_start":("clean",),"marinade_end":("marinade_start",),
             "floured":("marinade_end",),"loaded":("oil_ready","floured"),
             "turned":("loaded",),"seared":("turned",),"finished":("seared",)}
    counter_names = {name for s in stages.values() for name in s["limits"]
                     if name.endswith("_s") and not name.endswith("_at_s")}
    previous_s = {name:0. for name in counter_names}
    for i,row in enumerate(rows):
        tick = row["tick"]
        check(type(tick) is int and tick==i,"missing reset or non-contiguous control samples")
        total = tick
        v = row["values"]
        if task=="01C3":
            if not i:
                identities = set(row["shrimp"])
            actual = shrimp(i,row["shrimp"],identities,previous,timing)
        if not i:
            check(not missed(v,start),"invalid initial state")
            check(len(doses(text,row["lots"]))==len(text["ingredients"]),"pre-used ingredients")
            check(not row["served_ids"],"served food at reset")
            for name in counter_names:
                check(number(v[name])==0,"advanced process clock at reset")
            continue
        for name in counter_names:
            now = number(v[name])
            # A process clock is the integrated duration of the measured
            # condition per item. Never sum parallel durations across items.
            check(0<=now<=i/hz+1e-6 and -1e-6<=now-previous_s[name]<=1/hz+1e-6,
                  "invalid process clock: "+name)
            previous_s[name]=now
        prior=set(spans)
        problems=[]
        for key,spec in stages.items():
            errors=[]
            for name,(lo,hi) in spec["limits"].items():
                x=number(v[name])
                if ((lo is None and hi is None and x<=0)
                        or (lo is not None and x<lo-1e-6) or (hi is not None and x>hi+1e-6)):
                    errors.append(name)
            if not errors and prior.issuperset(needs.get(key,())):
                if key!="served":
                    spans.setdefault(key,i)
            if key=="served" or (key not in spans and errors):
                problems.extend(errors)
            # Overrunning a time range cannot be hidden by passing through it.
            if any(n in counter_names and spec["limits"][n][1] is not None
                   and v[n]>spec["limits"][n][1]+1e-6 for n in errors):
                spans.pop(key,None)
        # Progress and the terminal conditions remain separate. Only a
        # measured held serving state can satisfy the final milestone.
        end_errors=missed(v,final)
        serve = stages["served"]["limits"]
        end_errors.extend(n for n in problems if n in serve)
        ids=row["served_ids"]
        check(isinstance(ids,(tuple,list)) and all(isinstance(n,str) and n for n in ids),
              "untracked serving")
        if not ids or len(set(ids))!=len(ids):
            end_errors.append("identity")
        if task=="01C3" and (actual!=14 or set(ids)!=identities):
            end_errors.append("shrimp_history")
        if task in PORTIONS and len(set(ids))!=PORTIONS[task]:
            end_errors.append("portion_count")
        if number(row["assist_N"])!=0 or number(row["min_support_N"])<=0:
            end_errors.append("release")
        if number(row["max_speed_m_s"])<0 or row["max_speed_m_s"]>.05:
            end_errors.append("motion")
        unused=doses(text,row["lots"])
        if unused:
            end_errors.append("unused_ingredient")
        current=frozenset(ids)
        tail = 0 if end_errors else (tail+1 if current==prev_ids else 1)
        prev_ids=current
    check(total>=0,"empty measurements")
    held=tail>ceil(contract["timing"]["release_s"]*hz)
    facts.update({name:name in spans for name in stages})
    facts["served"]=held
    decision=verdict(text,dict(goal=text["goal"],**clauses),dict(goal=held,**facts),facts)
    decision.update(steps=total,release_s=max(0,tail-1)/hz,first_ticks=spans,
                    missing_facts=problems,final_errors=end_errors if total else ["no_motion"],
                    unused=unused if total else [])
    return decision


def assess(contract,text,rows):
    """Evaluate only measured states. Uninstrumented channels have no default."""
    task=contract["id"]
    if task in operation_judge.BINDINGS:
        return operation_judge.assess(contract,text,rows)
    if task not in TASKS:
        return dict(status="unmapped",decision=None)
    try:
        evaluate = (inventory_judge.evaluate if task in inventory_judge.CLAUSES
                    else crepe_judge.evaluate if task=="07C1" else recipe)
        decision=evaluate(contract,text,rows)
        check(set(decision["witnesses"])==set(config(task)["progress_milestones"]),
              "milestone mismatch")
        return dict(status="measured",decision=decision)
    except (TypeError,ValueError,KeyError,IndexError,ArithmeticError,AttributeError) as exc:
        return dict(status="missing_or_invalid",decision=None,reason=str(exc))


def bind(preparation):
    """Bind before the run. Score once on the trusted host after Session.run ends."""
    contract=preparation.evaluation_contract()
    task=contract["id"]
    revision=preparation.row["revision"]
    check(task in TASKS and task==preparation.task,"unmapped task or contract mismatch")
    report={}

    def judge(record,rows):
        report.clear()
        check((record["task_id"],record["revision"])==(task,revision),"judge revision mismatch")

        def observations():
            for entry in rows:
                raw=entry["physical"]
                tick=entry["tick"]
                check(type(tick) is int and ("tick" not in raw or
                      (type(raw["tick"]) is int and raw["tick"]==tick)),"host clock mismatch")
                yield dict(raw,tick=tick)
        report.update(assess(contract,preparation.text,observations()))
        return report["decision"]
    judge.report=report
    return judge
