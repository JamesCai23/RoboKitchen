"""Offline-only recipe evidence. Never synthesize missing control or delivery ticks."""
from math import ceil, fsum, isclose
from .decisions import verdict
from .inventory_judge import number
from .physical import missed
from .registry import check
from .recipe_rules import TIME_BOUNDS
from .task_judge import (doses, specification, PORTIONS, PRESENTATION, SHRIMP_AFTER,
                                  ALTERNATE_PROBES,probe,serving_limits,salad_portions,fork_opening,threshold,early_roast,terminal_clock_errors)


def station_bounds(samples, first, hz=20):
    """Bound the union of hot contact from cumulative per-station clocks.

    At most one increment per station/side per control step. Simultaneous
    contacts cannot be added. Only the maxima over disjoint time ranges add.
    """
    check(type(first) is int and first>0 and samples, "missing first pan contact")
    last=first-1
    prev=[0.]*12
    lower=0.
    for tick,c in samples:
        check(type(tick) is int and tick>last,"nonmonotone hot observation")
        check(len(c)==6 and all(len(row)==2 for row in c),"expected six bilateral probes")
        values=[number(x) for row in c for x in row]
        increments=[x-y for x,y in zip(values,prev)]
        check(min(values)>=0 and min(increments)>=-1e-7 and
              max(increments)<=(tick-last)/hz+1e-6,"impossible contact clock")
        lower+=max(0,max(increments))
        last,prev=tick,values
    upper=(last-first+1)/hz
    return lower,upper,[max(prev[face::2]) for face in (0,1)]


def shrimp_proof(reset, events, end, spans):
    original=reset["shrimp"]
    check(len(original)==14 and set(original)==set(end["served_ids"]),"shrimp identities")
    for key,unit in original.items():
        check(number(unit["vein_g"])>0 and number(unit["flour_g"])==0
              and probe("01C3",unit,"sear_mm2")==0 and number(unit["opacity_gain"])==0,
              "non-raw shrimp")
    check(spans["marinade_end"]-spans["marinade_start"]>=12000,"short marinade")
    sear=next(row for row in events if row["tick"]==spans["seared"])
    prep=next(row for row in events if row["tick"]==spans["floured"])
    bounds={}
    for key in original:
        p=prep["shrimp"][key]
        check(number(p["flour_g"])>0 and number(p["vein_g"])==0,"missing coat or retained vein")
        unit=sear["shrimp"][key]
        first,turn=unit["first_hot_tick"],unit["turn_tick"]
        check(type(turn) is int and type(first) is int and
              max(spans["floured"],spans["oil_ready"])<first<turn<=sear["tick"],
              "unwitnessed first contact or turn")
        readings=[(r["tick"],r["shrimp"][key]["contact_s"]) for r in events
                  if first<=r["tick"]<=sear["tick"] and "contact_s" in r.get("shrimp",{}).get(key,{})]
        low,high,faces=station_bounds(readings,first)
        low_s,high_s=TIME_BOUNDS["01C3","shortest_sear_s"]
        check(readings[-1][0]==sear["tick"] and min(faces)>0 and low>=low_s-1e-6 and high<=high_s+1e-6,
              "insufficient bilateral sear bounds: "+key)
        check(number(unit["opacity_gain"])>0 and probe("01C3",unit,"sear_mm2")>0,"unverified doneness")
        bounds[key]=[low,high]
    return bounds


def within(value, bound):
    x=number(value)
    low,high=bound
    if low is None and high is None:
        return x>0
    return (low is None or low-1e-6<=x) and (high is None or x<=high+1e-6)


def cover_veto_02C1(evidence):
    q=evidence["covered_valve"]
    z,=[x for x in evidence["material_time"] if x["field"]=="covered_rice_s"]
    (a,u),(b,v)=q["stock_C"]
    check(q["source"] and q["source"]==evidence["reset"]["valve_source"]
          and number(q["valve_min_deg"])<=number(q["valve_max_deg"])
          and q["first"]==z["start_tick"]+1<=a<b==q["last"]==z["end_tick"]
          and 0<=q["off_steps"]<=q["steps"]==z["substeps"],"unbound valve evidence")
    # A cold/off witness only. 91 is the stock component of the selected
    # simmer-entry condition (workflow.py:534). No extrapolation of bubbles
    # from isolated temperatures. No positive criterion on nominal angle.
    if q["off_steps"]==q["steps"] and max(number(u),number(v))<91:
        return {"covered_command_off_s":q["off_steps"]*z["dt_s"],
                "stock_mid_C":u,"stock_end_C":v}
    return {}


def material_intervals(ordered, records, clocks):
    """Bind physical integrals to their original observation times. No clock substitution."""
    ranges={}
    samples={r["tick"]:r["values"] for r in ordered}
    for item in records:
        name=item["field"]
        a,b=item["start_tick"],item["end_tick"]
        check(name in clocks and type(a) is int and type(b) is int and 0<=a<b
              and a in samples and b in samples,"unmapped material clock interval")
        check(isinstance(item["source"],str) and item["source"].strip(),"unlocated material clock")
        count,dt=item["substeps"],item["dt_s"]
        check(type(count) is int and count>0,"empty physical integral")
        if isinstance(dt,list):
            check(len(dt)==count and all(number(x)>0 for x in dt),"invalid integration steps")
            seconds=fsum(dt)
        else:
            check(number(dt)>0,"invalid fixed step")
            seconds=dt*count
        actual=number(samples[b][name])-number(samples[a][name])
        check(isclose(actual,number(item["integrated_s"]),abs_tol=1e-6)
              and isclose(seconds,actual,abs_tol=1e-6),"material time disagrees with measurements")
        spans=ranges.setdefault(name,[])
        check(all(b<=i or a>=j for i,j in spans),"overlapping material clock records")
        spans.append((a,b))
    return ranges


def first_egg_landings(reset,events,evidence):
    """03C3 prefix diagnostic. A repeat landing can never be undone later."""
    from math import dist
    end=evidence["observed_through_tick"]
    check(type(end) is int and end==len(events) and not evidence.get("tail")
          and "terminal_tick" not in evidence,"incomplete or conflicting egg prefix")
    wells=evidence["wells"]
    check(len(wells)==4 and {w["dip_id"] for w in wells}==set(range(4)),
          "four separate targets required")
    targets={w["dip_id"]:w["centre"] for w in wells}
    check(all(len(x)==2 and all(number(v)==v for v in x) for x in targets.values()) and
          all(dist(targets[i],targets[j])>=.04 for i in targets for j in targets if i<j),
          "ambiguous spoon targets")
    seen={}
    prev=reset["yolk_support"]
    check(prev==[4]*4 and not any(reset["broken"]),"egg initial support")
    for t,r in enumerate(events,1):
        check(r["tick"]==t and r["source"] and all(len(r[k])==4 for k in
              ("yolk_support","broken","fracture_work_J","yolk_xyz")),"incomplete egg recording")
        for i,s in enumerate(r["yolk_support"]):
            if i in seen or s!=0:continue
            check(prev[i]==-1 and r["broken"][i] and number(r["fracture_work_J"][i])>0 and
                  all(w["end_interval"]<t for w in wells),"unobserved fracture or drop")
            p=r["yolk_xyz"][i]
            hits=[j for j,q in targets.items() if dist(p[:2],q)<.020]
            check(len(hits)==1,"ambiguous first target")
            seen[i]=dict(tick=t,source=r["source"],egg_id=i,dip_id=hits[0])
        prev=r["yolk_support"]
    check(len(seen)==4 and sorted(evidence["first_landings"],key=lambda x:x["egg_id"])==
          [seen[i] for i in range(4)],"unverified first egg landings")
    distinct=len({x["dip_id"] for x in seen.values()})
    return dict(status="measured_operation",observations=end+1,observed_through_tick=end,
                decision=None,realtime_verified=False,first_landings=list(seen.values()),
                distinct_targets=distinct,irreversible_failure=distinct<4,
                operation="one first landing per target")


def tap_errors_06C5(rows):
    # One first peak from the selected solver. Never infer failure from
    # absent observations. Raw forces and resonance remain mandatory.
    taps=[r for r in rows if "base_tap_N" in r["values"] or "tap_resonance_Hz" in r["values"]]
    check(len(taps)<=1,"ambiguous first bottom tap")
    if not taps:return {}
    t=taps[0]["values"]
    check(number(t["base_tap_N"])>0 and number(t["tap_resonance_Hz"])>0,"unbound bottom tap")
    return {k:t[k] for k,ok in (("tap_core_C",number(t["tap_core_C"])>=93),
                ("tap_set_min",number(t["tap_set_min"])>.92),
                ("tap_base_brown",number(t["tap_base_brown"])>.29),
                ("tap_Q",number(t["tap_Q"])>18),
                ("tap_on_rack",number(t["tap_on_rack"])==0),
                ("tap_bake_integral_s",number(t["tap_bake_integral_s"])>=1949.99)) if not ok}


def apple_flatten_03C5(ordered):
    """True on a measured palm load, False only on a complete zero series."""
    if len(ordered)!=ordered[-1]['tick']+1:return None
    peak=any('palm_fruit_N' in r['values'] and number(r['values']['palm_fruit_N'])>0 for r in ordered)
    xs=[number(r['values']['palm_compression']) for r in ordered if 'palm_compression' in r['values']]
    # Prior 604 records measured the contact force directly, but did not
    # export this irreversible compaction. Absence alone does not prove a miss.
    if not xs:return True if peak else None
    if len(xs)!=len(ordered) or xs[0]!=0 or xs!=sorted(xs) or xs[-1]>1:return None
    if peak and xs[-1]>0:return True
    if xs[-1]==0 and not peak:return False
    return None

def measure(prep, evidence):
    """Only complete same-run witnesses may yield a positive. Gaps cannot prove failure."""
    task=prep.task
    contract=prep.evaluation_contract()
    timing=contract["timing"]
    hz=timing["control_hz"]
    check(hz==20 and task==contract["id"],"wrong recipe clock")
    rules=specification(task)
    start=contract["checkpoints"][0]["limits"]
    final=serving_limits(contract)
    reset,events,tail=evidence["reset"],list(evidence["events"]),list(evidence["tail"])
    check(reset["tick"]==0 and not reset["served_ids"] and not missed(reset["values"],start),
          "invalid physical reset")
    check(len(doses(prep.text,reset["lots"]))==len(prep.text["ingredients"]),"pre-used supplies")
    check(events,"missing physical events")
    if task=="03C3" and "first_landings" in evidence:
        return first_egg_landings(reset,events,evidence)
    # A trace can finish before plating. Require a terminal sample independently
    # located by the reader in the original run, never infer it from a gap.
    terminal=evidence.get("terminal_tick")
    if terminal is not None:
        check(type(terminal) is int and (tail or events)[-1]["tick"]==terminal,
              "terminal sample does not match recorded endpoint")
    if not tail:
        check(type(terminal) is int and events[-1]["tick"]==terminal and "lots" in events[-1],
              "missing terminal measurement")
    ordered=[reset,*events,*tail]
    if task=="03C4":
        ordered=list(fork_opening(ordered))
    reset,end=ordered[0],ordered[-1]
    for r in ordered:
        check(type(r["tick"]) is int and isinstance(r.get("source"),str) and r["source"].strip(),
              "missing tick or source locator")
        check(not ({"success","decision","reward","progress"} & r.keys()),"outcome in observations")
    check(all(x["tick"]<y["tick"] for x,y in zip(ordered,ordered[1:])),"duplicate or reversed ticks")
    limits={name:bound for rule in rules.values() for name,bound in rule["limits"].items()}
    clocks={n:(0,0.) for n in limits if n.endswith("_s") and not n.endswith("_at_s")}
    # The per-animal proof below handles these intervals directly. A sum
    # across simultaneous contact sites cannot be used as an exact clock.
    bounded={"shortest_sear_s","longest_sear_s","min_reverse_contact_s"} if task=="01C3" else set()
    for key in bounded:
        clocks.pop(key)
    alternatives=ALTERNATE_PROBES.get(task,{})
    integrals=evidence.get("material_time",[])
    stir=task=="02C4" and any("open_stir_pasta_s" in r["values"] for r in ordered)
    if stir:
        clocks["open_stir_pasta_s"]=(0,0.)
    mapped=material_intervals(ordered,integrals,clocks)
    if stir:
        windows=[]
        for name in ("covered_pasta_s","open_stir_pasta_s"):
            spans=mapped.get(name,[])
            seconds=fsum(v["integrated_s"] for v in integrals if v["field"]==name)
            check(isclose(seconds,number(end["values"][name]),abs_tol=1e-6),
                  "incomplete pasta integral: "+name)
            windows.extend(spans)
        windows.sort()
        check(all(b<=c for (_,b),(c,_) in zip(windows,windows[1:])),
              "overlap of stirring and covered pasta")
    for n in alternatives.keys() & limits.keys():
        check(limits[n]==(None,None),"alternate probe for a bounded quantity")
    prior=SHRIMP_AFTER if task=="01C3" else {}
    gesture=PRESENTATION.get(task)
    spans={}
    for row in ordered:
        t,v=row["tick"],row["values"]
        for name in clocks:
            if name not in v and row is not reset and row is not end:continue
            before,x=clocks[name]
            val=number(v[name])
            integrated=any(a<=before<t<=b for a,b in mapped.get(name,()))
            check(val>=0 and (t!=0 or val==0) and -1e-6<=val-x
                  and (integrated or val-x<=(t-before)/hz+1e-6),"invalid integrated duration "+name)
            clocks[name]=t,val
        if not t:continue
        known=set(spans)
        for key,rule in rules.items():
            if key=="served" or key in known or not known.issuperset(prior.get(key,())):continue
            if all(n in bounded or ((n in v or alternatives.get(n) in v)
                                    and threshold(task,v,n,b)) for n,b in rule["limits"].items()):
                if key=="seared" and task=="01C3" and not row.get("shrimp"):
                    continue
                spans[key]=t
        if gesture and gesture in v and within(v[gesture],limits[gesture]) and (
                task!="01C3" or "finished" in known):
            spans.setdefault("presentation",t)
    required={**final,**rules["served"]["limits"]}
    if gesture:required.pop(gesture,None)
    duration=ceil(timing["release_s"]*hz)
    continuous=len(ordered)==end["tick"]+1
    observed_tail=len(tail)>duration and end["tick"]-tail[0]["tick"]==len(tail)-1
    # A measured terminal failure stands even if some other probe could
    # never fire (e.g. a plate load when the fish stayed in the oven).
    violations={}
    if task=="02C1" and not tail and "hard_rice_g" in end["values"]:
        # The tenderness probe is made before transfer to the four bowls.
        # A terminal probe can disprove cooking without inventing plate loads.
        doses(prep.text,end["lots"])
        hard=number(end["values"]["hard_rice_g"])
        check(hard>=0,"negative mass of hard rice")
        if hard>0 and within(clocks["covered_rice_s"][1],limits["covered_rice_s"]):
            violations["hard_rice_g"]=hard
    if continuous or observed_tail:
        for n,b in required.items():
            if n in end["values"] or alternatives.get(n) in end["values"]:
                x=probe(task,end["values"],n)
                if not within(x,b):violations[n]=x
    invalid={}
    if task=="06C5":
        # The written bread check requires hollow sound, not merely
        # nonzero Hertz. Apply the exact selected solver's simultaneous
        # core, set, brown, resonance, rack and bake thresholds.
        try:
            taps=tap_errors_06C5(ordered)
        except KeyError as e:
            return dict(status="partial",decision=None,missing=[str(e.args[0])])
        if taps:
            invalid.update(taps)
            spans.pop("transformation",None)
    # These readers measure every post-reset control, including zero
    # transfer before the operation. A single absent reading is unknown.
    if task in ("03C1","03C2"):
        channel="skimmed_foam_g" if task=="03C1" else "wet_faces"
        if not continuous or any(channel not in row["values"] for row in ordered[1:]):
            return dict(status="partial",decision=None,missing=[channel+" continuous controls"])
        measured=[number(row["values"][channel]) for row in ordered[1:]]
        if task=="03C1":
            check(min(measured)>=0 and all(a<=b+1e-7 for a,b in zip(measured,measured[1:])),
                  "inconsistent cumulative skimmed mass")
        else:
            check(all(0<=x<=6 and x==int(x) for x in measured),"invalid wet face count")
        peak=max(measured)
        if not within(peak,limits[channel]):invalid[channel]=peak
    if task=="02C1" and ("covered_valve" in evidence or "valve_source" in reset):
        try:
            off=cover_veto_02C1(evidence)
        except KeyError as e:
            return dict(status="partial",decision=None,missing=[str(e.args[0])])
        if off:
            invalid.update(off)
            spans.pop("transformation",None)
    premature=None
    if task=="04C5":
        check(abs(number(reset["values"]["fish_roast_J"]))<=1e-6,"preheated fish at reset")
        for r in ordered[1:]:
            if "fish_roast_J" not in r["values"]:continue
            q=early_roast(r["values"])
            if q is not None:
                premature=r["tick"]
                invalid["fish_roast_J"]=q
                break
    invalid.update(terminal_clock_errors(task,limits,end["values"],station_proof=True))
    # Explicit cumulative counters and every-control measurements can
    # disprove an operation. A missing event in sparse data cannot.
    if task=="02C2" and observed_tail and events[-1]["tick"]+1==tail[0]["tick"]:
        # The 24-piece reader inspects both broad faces immediately before
        # release. Browning is accumulated on the food, not on the pan.
        name="min_tofu_face_brown_g"
        field=alternatives[name]
        if field in events[-1]["values"]:
            samples=[probe(task,r["values"],name) for r in ordered if field in r["values"]]
            check(all(x<=y+1e-8 for x,y in zip(samples,samples[1:])), "decreasing tofu reaction")
            if samples[-1]==0:
                invalid[field]=0.
                for key,stage in rules.items():
                    if name in stage["limits"]:spans.pop(key,None)
    if task=="06C2" and observed_tail and "vent_cuts" in end["values"]:
        # Each lid stores its irreversible cut and accumulated blade work.
        # Only a measured terminal count can disprove the twelve cuts.
        cuts=[number(r["values"]["vent_cuts"]) for r in ordered if "vent_cuts" in r["values"]]
        check(all(0<=x<=12 and x==int(x) for x in cuts) and cuts==sorted(cuts),
              "invalid cumulative vent count")
        if not within(cuts[-1],limits["vent_cuts"]):invalid["vent_cuts"]=cuts[-1]
    if task=="02C3" and "egg_transfer_g" in end["values"]:
        # The reader binds this counter to the complete route and terminal
        # ledger. Stock -> dish is preparation, not transfer out of the dip.
        check("lots" in end and (continuous or observed_tail or
              (type(terminal) is int and terminal==end["tick"])), "incomplete egg endpoint")
        doses(prep.text,end["lots"])
        previous=0.
        for r in ordered:
            if "egg_transfer_g" not in r["values"]:continue
            mass=number(r["values"]["egg_transfer_g"])
            check(mass>=0 and mass>=previous-1e-8 and (r["tick"] or mass==0),
                  "invalid cumulative egg transfer")
            previous=mass
        if previous==0:
            check(all(number(r["values"]["min_egg_film_g"])==0 for r in ordered
                      if "min_egg_film_g" in r["values"]), "egg film without egg transfer")
            invalid["egg_transfer_g"]=0.
            # Nonzero withdrawal alone cannot establish coating on all four.
            for key,stage in rules.items():
                if "min_egg_film_g" in stage["limits"]:spans.pop(key,None)
    if task=="02C5" and "sieved_curd_g" in end["values"]:
        mass=number(end["values"]["sieved_curd_g"])
        check(mass>=0 and all(number(r["values"]["sieved_curd_g"])<=mass+1e-6
              for r in ordered if "sieved_curd_g" in r["values"]),"invalid sieve counter")
        if mass==0:invalid["sieved_curd_g"]=mass
    if continuous and task=="04C4":
        water=[number(r["values"]["water_returned_g"]) for r in ordered[1:]
               if "water_returned_g" in r["values"]]
        if len(water)==end["tick"] and min(water)==max(water)==0:invalid["water_returned_g"]=0.
    for key,stage in rules.items():
        if invalid.keys() & stage["limits"].keys():spans.pop(key,None)
    if violations or (not tail and invalid):
        facts={k:k in spans for k in rules}
        facts["served"]=False
        phrases={k:s["phrase"] for k,s in rules.items()}
        decision=verdict(prep.text,dict(goal=prep.text["goal"],**phrases),
                         dict(goal=False,**facts),facts)
        decision.update(steps=end["tick"],first_ticks=spans,final_errors=list(violations),
                        process_violations=invalid)
        if premature is not None:decision["first_violation_tick"]=premature
        return dict(status="measured_events",decision=decision,observations=len(ordered),
                    control_seconds=end["tick"]/hz,material_intervals=integrals,realtime_verified=False,
                    terminal_violations=violations)
    check(tail,"missing release measurements")
    ids=end["served_ids"]
    check(isinstance(ids,list) and all(isinstance(x,str) and x for x in ids),"invalid serving ids")
    check(len(ids)==len(set(ids))==PORTIONS.get(task,1),"uncorroborated portions")
    check(not doses(prep.text,end["lots"]),"unused ingredient")
    window=end.get("release_window")
    if window is None:
        check(len(tail)>=duration+1 and end["tick"]-tail[0]["tick"]==len(tail)-1,
              "missing continuous release")
        begin=tail[0]["tick"]
    else:
        begin=window["first_tick"]
        check(len(tail)==1 and type(begin) is int and events[-1]["tick"]<begin
              and end["tick"]-begin>=duration and window["sample_count"]==end["tick"]-begin+1,
              "invalid release interval")
        check(window["identity_changes"]==0 and set(window["always_supported_ids"])==set(ids),
              "identity changed during release")
        check(number(window["max_assist_abs_N"])==0 and number(window["min_support_N"])>0
              and 0<=number(window["max_speed_m_s"])<=.05,"release envelope")
        for n,b in required.items():
            field=alternatives.get(n,n) if alternatives.get(n) in end["values"] else n
            lo,hi=map(number,window["extrema"][field])
            if field.endswith("_fraction"):
                check(0<=lo<=hi<=1,"invalid fraction range")
            check(lo<=probe(task,end["values"],n)<=hi and within(lo,b) and within(hi,b),
                  "release range "+n)
    for r in tail:
        if task=="05C2":
            check(salad_portions(r),"missing small bowl, surplus or potato halves")
        check(len(r["served_ids"])==len(ids) and set(r["served_ids"])==set(ids),"unstable identity")
        check(number(r["assist_N"])==0 and number(r["min_support_N"])>0
              and 0<=number(r["max_speed_m_s"])<=.05,"unsupported or moving serving")
        for n,b in required.items():
            check(within(probe(task,r["values"],n),b),"release value "+n)
    missing=[k for k in rules if k!="served" and k not in spans]
    if gesture and spans.get("presentation",begin)>=begin:missing.append("presentation")
    if missing and task=="03C4" and len(ordered)==end["tick"]+1 and missing==["transformation"]:
        # Every sample contains a seam reading, allowing us to distinguish
        # a measured premature test from a missing instrument.
        complete=all("_opening_under_load" in r["values"] and not r["values"]["_unmeasured_opening"] and "opaque_fillets" in r["values"]
                     and "cooked_fillets" in r["values"] for r in ordered)
        loaded=any(number(r["values"].get("fork_flake_N",0))>0 for r in ordered)
        if complete and loaded and not any(r["values"]["_opening_under_load"] for r in ordered):
            missing=[]
    if missing and not invalid:
        return dict(status="partial",missing=missing,first_ticks=spans,decision=None)
    if task=="03C5" and "preparation" in spans:
        flattened=apple_flatten_03C5(ordered)
        if flattened is None:
            return dict(status="partial",missing=["fruit hand contact"],decision=None)
        if not flattened:
            invalid["palm_compression"]=0.
            spans.pop("preparation")
    detail={}
    if task=="01C3":
        detail["contact_bounds_s"]=shrimp_proof(reset,events,end,spans)
    clauses={k:s["phrase"] for k,s in rules.items()}
    facts={k:k in spans for k in rules}
    facts["served"]=not (invalid.keys() & rules["served"]["limits"].keys())
    decision=verdict(prep.text,dict(goal=prep.text["goal"],**clauses),dict(goal=facts["served"],**facts),facts)
    check(not invalid or not decision["success"],"unmapped process violation")
    decision.update(steps=end["tick"],release_s=(end["tick"]-begin)/hz,first_ticks=spans)
    if invalid:decision.update(process_violations=invalid)
    if premature is not None:decision["first_violation_tick"]=premature
    return dict(status="measured_events",decision=decision,observations=len(ordered),
                control_seconds=end["tick"]/hz,material_intervals=integrals,realtime_verified=False,
                sources=[(r["tick"],r["source"]) for r in ordered],**detail)
