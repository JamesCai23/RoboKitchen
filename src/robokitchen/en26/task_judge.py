"""Unified EN26 trusted-host judge. Declared rules are distinct from trace coverage."""
from math import ceil
from . import operation_judge, inventory_judge, crepe_judge
from .decisions import verdict
from .inventory_judge import number
from .physical import missed
from .recipe_rules import RULES, time_ok
from .registry import check, config

TASKS = (set(RULES) | {"07C1"} | set(inventory_judge.CLAUSES) | set(operation_judge.BINDINGS))

# Track primary portions, never garnishes. A row for a portion can identify
# a composite (e.g. a sliced steak or a four-layer sandwich).
PORTIONS = {
    "01C1":1,"01C2":4,"01C3":14,"01C5":4,
    "02C1":4,"02C2":2,"02C3":4,"02C4":2,"02C5":1,
    "03C1":8,"03C2":1,"03C3":2,"03C4":4,"03C5":4,
    "04C1":4,"04C2":6,"04C3":6,"04C4":4,"04C5":2,
    "05C1":8,"05C2":32,"05C3":4,"05C4":2,"05C5":4,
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


ALTERNATE_PROBES = {
    "03C3":{"coriander_on_eggs_g":"paired_plate_coriander_g"},
    "01C5":{"min_golden_area_mm2":"min_golden_fraction"},
    "02C2":{"min_tofu_face_brown_g":"min_tofu_face_brown_fraction"},
    "03C4":{"separated_flake_g":"opened_seam_mm2"},
    "04C1":{"min_face_brown_g":"min_face_brown_fraction"},
    "08C5":{"min_skin_brown_g":"min_skin_brown_fraction",
            "browned_butter_g":"butter_brown_fraction"},
    "05C2":{"vinaigrette_mix_J":"emulsion_formation_fraction"},
    "05C1":{"min_golden_area_mm2":"min_golden_fraction",
            "browned_edges_g":"browned_edges_fraction"},
    "03C2":{"min_face_brown_g":"min_face_brown_fraction"},
    "05C4":{"min_browned_area_mm2":"min_browned_fraction",
            "carryover_J":"min_core_rise_K_after_heat_off"},
    "01C3":{"min_browned_area_mm2":"min_browned_fraction",
            "sear_mm2":"brown_fraction"},
}


def probe(task, row, name):
    """Alternative evidence of *presence* only. Never convert a fraction to mass."""
    alt=ALTERNATE_PROBES.get(task,{}).get(name)
    if alt and alt in row:
        x=number(row[alt])
        if alt.endswith("_fraction"):
            check(0<=x<=1,"invalid fraction "+alt)
        if name in row:
            check((number(row[name])>0)==(x>0),"contradictory readings for "+name)
        return x
    return number(row[name])


def threshold(task, values, name, bound):
    lo,hi=bound
    if task=="03C4" and name in ("fork_flake_N","separated_flake_g"):
        return values["_opening_under_load"]
    x=probe(task,values,name)
    if task=="10C3" and name=="tender_potato_g":
        # Verify the whole peeled batch, not just the first soft chunk.
        # Reuse the existing mass tolerance. No minimum cooking time.
        peeled=number(values["peeled_chunks_g"])
        return x>0 and peeled>0 and abs(x-peeled)<=1e-6
    if task=="10C2" and name=="min_tray_before_load_C":
        return x>130
    if task=="02C4" and name=="covered_pasta_s" and "open_stir_pasta_s" in values:
        # Validated independently as disjoint, submerged low-heat periods.
        extra=number(values["open_stir_pasta_s"])
        if x<=0 or extra<0 or number(values["stir_contacts"])<2:return False
        x+=extra
    if lo is None and hi is None:return x>0
    return (lo is None or x>=lo-1e-6) and (hi is None or x<=hi+1e-6)


def terminal_clock_errors(task, limits, values, *, station_proof=False):
    """Require actual cumulative counters at the last observation, never a cached stage.

    Material integrals and coverage are checked by the dense or event reader.
    A sparse shrimp interval is bounded independently by bilateral station loads.
    Event stamps are not durations. For basting the reader emits censored times
    until the first actual oil deposit, then retains that measured event time.
    """
    failed = {}
    for name, (lo, hi) in limits.items():
        if not name.endswith("_s"):
            continue
        if name.endswith("_at_s"):
            if name != "baste_at_s":
                continue
            # Lack of oil at a censored reading cannot date a deposition.
            if number(values["min_baste_g"]) <= 0:
                continue
        if station_proof and task == "01C3" and name in (
                "shortest_sear_s","longest_sear_s","min_reverse_contact_s"):
            continue
        x = number(values[name])
        if task == "02C4" and name == "covered_pasta_s":
            x += number(values.get("open_stir_pasta_s",0))
        if not time_ok(task, name, x):
            failed[name] = x
    return failed


def serving_limits(contract):
    limits=contract["checkpoints"][-1]["limits"]
    if contract["id"]=="05C2":
        # Six is recipe yield. The written serving action is one small
        # bowl plus a remainder. Inventory tracks the 32 cut halves.
        return {n:b for n,b in limits.items() if n!="servings"}
    return limits


def salad_portions(row):
    reserve,main,small=row["bowl_nodes"]
    all_ids=reserve+main+small
    check(all(type(x) is int and 0<=x<32 for x in all_ids),"unknown potato node")
    return (bool(main) and bool(small) and sorted(all_ids)==list(range(32))
            and set(row["served_ids"])==set(map(str,all_ids)))


def fork_opening(readings):
    """Use actual opening under fork load. Resting a fork on an existing cut is insufficient."""
    prior=channel=None
    for row in readings:
        v=row["values"]
        field=next((n for n in ("opened_seam_mm2","separated_flake_g") if n in v),None)
        if field:
            check(channel in (None,field),"changed salmon separation instrument")
            channel=field
            measured=number(v[field])
            check(measured>=0,"negative separation")
            if prior is None:
                check(measured==0,"no closed salmon seam reference")
            increase=prior is not None and measured>prior
            loaded=increase and "fork_flake_N" in v and number(v["fork_flake_N"])>0
            valid=loaded and number(v["opaque_fillets"])==4 and number(v["cooked_fillets"])==4
            # Count only a measured *increase* under load. Existing gaps
            # remain in the baseline even after a premature fork test.
            row=dict(row,values=dict(v,_opening_under_load=valid,
                                    _unmeasured_opening=increase and "fork_flake_N" not in v))
            prior=measured
        else:
            # No private derived observation may come from the submitting host.
            check("_opening_under_load" not in v,"unbound fork observation")
        yield row


def early_roast(values):
    """04C5. Direct heat delivered to salmon during the potato-only roast."""
    q=number(values["fish_roast_J"])
    if q>1e-6 and number(values["grill_heat_J"])<=1e-6:
        return q
    return None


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
            check(a==b==raw==0 and number(p["vein_g"])>0 and probe("01C3",p,"sear_mm2")==0
                  and number(p["opacity_gain"])==0 and number(p["flour_g"])==0, "non-raw shrimp")
        if a+b>0 and key not in timing:
            timing[key]=raw>=600-1e-6 and number(p["flour_g"])>0 and number(p["vein_g"])==0
        if (timing.get(key,False) and min(a,b)>0 and time_ok("01C3","shortest_sear_s",a+b)
                and number(p["inversions"])>=1 and probe("01C3",p,"sear_mm2")>0
                and number(p["opacity_gain"])>0 and number(p["support_on_plate_N"])>0):
            plated+=1
    return plated


# A lift has to end before unsupported service. Forces at presentation are
# witnessed earlier and cannot be required simultaneously with release.
PRESENTATION = {"01C3":"fork_lift_N","01C4":"lift_N","02C4":"fork_load_N",
                "04C2":"lift_N","06C4":"slice_lift_N","10C4":"fork_torque_Nm"}
SHRIMP_AFTER = {"marinade_start":("clean",),"marinade_end":("marinade_start",),
                "floured":("marinade_end",),"loaded":("oil_ready","floured"),
                "turned":("loaded",),"seared":("turned",),"finished":("seared",)}


def recipe(contract, text, rows):
    task = contract["id"]
    stages = specification(task)
    hz = contract["timing"]["control_hz"]
    check(hz==20 and contract["checkpoints"][-1]["id"]=="served","invalid recipe timing or goal")
    start = contract["checkpoints"][0]["limits"]
    final = serving_limits(contract)
    facts = {k:False for k in stages}
    clauses = {k:s["phrase"] for k,s in stages.items()}
    spans, previous, timing = {},{},{}
    total, tail = -1, 0
    prev_ids = None
    problems = []
    # Only the shrimp recipe has a staged sequence of individual heat/contact
    # events. Garlic and oil can be prepared during the marinade.
    needs = SHRIMP_AFTER if task=="01C3" else {}
    gesture = PRESENTATION.get(task)
    shown = False
    counter_names = {name for s in stages.values() for name in s["limits"]
                     if name.endswith("_s") and not name.endswith("_at_s")}
    previous_s = {name:0. for name in counter_names}
    previous_stir=0.
    premature=None
    tray_probe=None
    for i,row in enumerate(fork_opening(rows) if task=="03C4" else rows):
        tick = row["tick"]
        check(type(tick) is int and tick==i,"missing reset or non-contiguous control samples")
        total = tick
        v = row["values"]
        if task=="03C4" and i:
            check("_opening_under_load" in v and "fork_flake_N" in v,"missing fork or separation reading")
        if task=="04C5":
            q=early_roast(v)
            if not i:check(abs(number(v["fish_roast_J"]))<=1e-6,"preheated fish at reset")
            if q is not None and premature is None:premature=(tick,q)
        if task=="02C4":
            stir=number(v.get("open_stir_pasta_s",0))
            covered=number(v["covered_pasta_s"])
            check(stir>=previous_stir and stir-previous_stir+covered-previous_s["covered_pasta_s"]
                  <=(1/hz if i else 0)+1e-6,"double-counted pasta clock")
            previous_stir=stir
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
        if gesture and number(v[gesture])>0 and (task!="01C3" or "finished" in prior):
            shown=True
        problems=[]
        for key,spec in stages.items():
            errors=[]
            for name,(lo,hi) in spec["limits"].items():
                if task=="10C2" and name=="min_tray_before_load_C":
                    # An immutable minimum over eight *first* tray contacts.
                    # Before that observation the milestone is not yet proved.
                    if name in v and v["first_cut"]+v["recut"]==8:
                        reading=number(v[name])
                        check(tray_probe is None or abs(tray_probe-reading)<=1e-6,
                              "inconsistent tray first-contact minimum")
                        tray_probe=reading
                    if tray_probe is None or not threshold(task,{name:tray_probe},name,(lo,hi)):
                        errors.append(name)
                    continue
                if name==gesture and shown:
                    continue
                if name in ALTERNATE_PROBES.get(task,{}):
                    check(lo is None and hi is None,"alternate probe for a bounded quantity")
                if not threshold(task,v,name,(lo,hi)):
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
        if task=="05C2" and len(set(ids))==32 and not salad_portions(row):
            end_errors.append("unaccounted_halves")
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
    invalid = {}
    if total:
        limits = {n:b for stage in stages.values() for n,b in stage["limits"].items()}
        invalid = terminal_clock_errors(task,limits,v)
        for key, stage in stages.items():
            if invalid.keys() & stage["limits"].keys():
                spans.pop(key,None)
                if key == "served":held=False
    if task=="08C1" and total>0:
        # Ambient waiting does not count. The reader reports a conservative
        # lower bound and a window upper bound from the same control stream.
        lower=number(v["onion_pre_spice_heat_s"])
        upper=number(v["onion_pre_spice_window_s"])
        check(0<=lower<=upper<=total/hz+1e-6, "invalid pre-spice onion bounds")
        check(time_ok(task,"onion_pre_spice_heat_s",lower)
              or not time_ok(task,"onion_pre_spice_heat_s",upper),
              "unresolved pre-spice onion heating interval")
    if task=="10C2" and total>0 and tray_probe is None:
        # Preserve an unfinished run before the last piece is loaded.
        # After a full bake of both batches, the reading is indispensable.
        baked=threshold(task,v,"bake_s",stages["transformation"]["limits"]["bake_s"])
        check(not (v["first_cut"]==v["recut"]==4 and baked),
              "missing tray first-contact minimum after baking")
    if premature is not None:spans.pop("transformation",None)
    facts.update({name:name in spans for name in stages})
    facts["served"]=held
    decision=verdict(text,dict(goal=text["goal"],**clauses),dict(goal=held,**facts),facts)
    if premature is not None:
        invalid["fish_roast_J"]=premature[1]
        decision["first_violation_tick"]=premature[0]
    if invalid:
        check(not decision["success"],"unmapped process violation")
        decision["process_violations"]=invalid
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
