"""Read-only audit of all 30 native operation traces.

The adapter never calls an action, a worker score function or a phase label.
It reports missing observables separately. Partial results never sign off a task.
"""
import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from .contracts import contract,S
from .scoring import number, vector, require, contacts
from .__main__ import unique

MAIZE="06E"
SOUP="09E"
PILOTS=(MAIZE,SOUP)
EXTRA=("06M","07M","09P")
ROUTES={
    "cold":("01E","07E","10E"),
    "washer":("03M","04M","05M"),
    "wet":("01M","02M","02P","08M","08E"),
    "oven":("09M","10M"),
    "fresh":("01P","02E","03E","03P","04P","04E","05P","05E","06P","07P","08P","10P"),
    "extra":EXTRA,
}
NATIVE_KEYS=tuple(sorted(PILOTS+sum(ROUTES.values(),())))
if NATIVE_KEYS!=tuple(sorted(S)):
    raise RuntimeError("Each operation needs exactly one native route.")


def domain(key,rows,hz,tail):
    from importlib import import_module
    name=next(n for n,keys in ROUTES.items() if key in keys)
    return import_module(".native_"+name,__package__).stages_for(key,rows,hz,tail)


BLADE,CLOTH,GRIDDLE,REST="SlottedBlade","LinenPad","Comal","StoneRest"
LADLE,POT,SPOON_REST="SoupLadle","ChowderPot","SpoonRest"
BOWLS=["Serving"+str(i) for i in range(3)]
PLATES=["CornPlateA","CornPlateB"]
CRUMBS=["Crumb"+str(i) for i in range(3)]


def hit(r,a,b):
    c=r["contacts_Ns"]
    return c.get(a+"/"+b,c.get(b+"/"+a,0))


def loads(r):
    f=r.get("load")
    return f.get("items",[f]) if f else []


def angle(r,x):
    return math.degrees(math.acos(min(1,max(-1,r["rot"][x][2][2]))))


def relative(r,a,b):
    return [x-y for x,y in zip(r["xyz_m"][a],r["xyz_m"][b])]


def instant(rows,condition):
    return next((r["time_s"] for r in rows if condition(r)),None)


def measured(ok,**evidence):
    return dict(status="pass" if ok else "fail",**evidence)


def proxy(ok,reason,**evidence):
    return dict(status="partial" if ok else "fail",gap=reason,**evidence)


def missing(reason):
    return dict(status="missing",gap=reason)


def layout(key):
    if key==MAIZE:
        return ["Tortilla"+str(i) for i in range(6)],PLATES,GRIDDLE,BLADE,REST,[BLADE,CLOTH]
    return [("Carrot" if i%2 else "Potato")+"%02d"%i for i in range(24)],BOWLS,POT,LADLE,SPOON_REST,[LADLE]


def valid_rotation(R):
    return (len(R)==3 and all(vector(x) for x in R) and
            all(abs(sum(x*y for x,y in zip(a,b))-int(i==j))<.01
                for i,a in enumerate(R) for j,b in enumerate(R)))


def native_inventory(key,rows):
    pieces,zones,src,tool,rest,tools=layout(key)
    first=rows[0]
    items={p["id"]:p for p in first["pieces"]}
    require(len(first["pieces"])==len(items) and set(items)==set(pieces),"inventory:identity")
    for i,pid in enumerate(pieces):
        p=items[pid]
        kind="corn tortilla" if key==MAIZE else ("carrot" if i%2 else "potato")
        require(p["source"]==kind and number(p["mass_g"]) and p["mass_g"]>0 and
                vector(p["dimensions_m"],True),"inventory:"+pid)
    names=set(pieces+zones+tools+[src,rest]+(CRUMBS if key==MAIZE else []))
    for r in rows:
        require(r["pieces"]==first["pieces"] and r["zones"]==first["zones"],"inventory:changed")
        require(all(a in r["xyz_m"] and vector(r["xyz_m"][a]) and valid_rotation(r["rot"][a])
                    for a in names),"pose:incomplete")
        contacts(r)
    return items,names


def diagnostics(key,rows,actors):
    if key in PILOTS:
        pieces,zones,source,tool,rest,tools=layout(key)
        fixed=zones+[source,rest]
        if key==SOUP and "CounterCloth" in rows[0]["xyz_m"]:
            tools=tools+["CounterCloth"]
    elif key=="09P":
        tools=sorted(rows[0]["fresh_kg"])
        pieces=[]
        fixed=["Cell"+str(i) for i in (1,2,3)]+["Bay"+str(i) for i in (1,2,3)]+["ServicePost"]
    else:
        tools=["Casserole","Saute"] if key=="06M" else ["Crepe","Saucier","AlloyPan"]
        pieces=[]
        fixed=[]
    times=[r["time_s"] for r in rows]
    dt=times[1]-times[0]
    require(number(dt) and dt>0,"clock:nonpositive")
    hz=min((10,20),key=lambda h:abs(dt-1/h))
    out={}
    out["clock"]=measured(all(abs(t-i/hz)<=.0005 and
                           abs(r["sim_s"]-rows[0]["sim_s"]-t)<=.0005
                           for i,(t,r) in enumerate(zip(times,rows))),
                           frames=len(rows),sample_hz=hz,duration_s=times[-1])
    out["joint_stream"]=measured(all(r.get("q") for r in rows))
    sequence=[f for r in rows for f in loads(r)]
    by_tool={}
    for actor in tools:
        values=[f for f in sequence if f.get("body")==actor]
        peak=max((f["peak_N"] for f in values),default=0.)
        by_tool[actor]=dict(peak_N=peak,
                            displacement_m=max(math.dist(r["xyz_m"][actor],rows[0]["xyz_m"][actor])
                                               for r in rows))
    out["bounded_assist"]=measured(bool(sequence) and all(
        f["body"] in tools and 0<=f["peak_N"]<=f["cap_N"]+1e-6 and
        f["cap_N"]<=120. and number(f["work_J"]) for f in sequence)
        and all(v["peak_N"]>.01 and v["displacement_m"]>.015 for v in by_tool.values()),
        actors=by_tool,other_body_ids=sorted(set(f["body"] for f in sequence)-set(tools)))
    out["held_consistent"]=measured(all(
        "held" in r and sorted(r.get("held_all",r["held"]) or [])==sorted(f["body"] for f in loads(r))
        for r in rows))
    peak={a:max(math.dist(r["xyz_m"][a],p["xyz_m"][a])*hz for p,r in zip(rows,rows[1:]))
          for a in actors}
    fastest=max(peak,key=peak.get)
    out["continuity"]=measured(peak[fastest]<=3.,fastest=fastest,peak_m_s=peak[fastest])
    if fixed:
        drift=max(math.dist(rows[0]["xyz_m"][a],r["xyz_m"][a]) for r in rows for a in fixed)
        out["fixed_supports"]=measured(drift<=.002,max_drift_mm=drift*1e3)
    free=[]
    for r in reversed(rows):
        if loads(r) or r.get("held") or r.get("held_all") or r.get("controls") or r.get("drive_N",0)>1e-6:
            break
        free.append(r)
    span=times[-1]-free[-1]["time_s"] if free else 0.
    required_s=5 if key=="06M" else 1
    tail=rows[-(hz*required_s+1):]
    excursion=max(math.dist(rows[-1]["xyz_m"][a],r["xyz_m"][a])
                  for r in tail for a in pieces+tools)
    out["release"]=measured(span>=required_s-.0001 and excursion<=.006,
                            released_s=span,max_final_excursion_mm=1000*excursion)
    out["no_hand_contact"]=measured(all(
        set(pair.split("/")).isdisjoint(pieces) or
        not any(w in pair.lower() for w in ("gripper","finger","hand"))
        for r in rows for pair in r["contacts_Ns"]))
    return out,hz,tail


def contained(row,pid,meta,zone):
    z=row["zones"][zone]
    xx,yy,zz=[x-y for x,y in zip(row["xyz_m"][pid],z["center_m"])]
    dx,dy,dz=meta["dimensions_m"]
    eps=.0015
    if "inside_m" in z:
        return all(abs(d)+h/2<=size/2+eps for d,h,size in
                   zip((xx,yy,zz),(dx,dy,dz),z["inside_m"])) and angle(row,pid)<=15
    # Soup vessels declare the bottom centre. Use the radial half-width,
    # avoiding centre-only credit for chunks over the lip.
    return (math.hypot(xx,yy)+max(dx,dy)/2<=z["radius_m"]+eps and
            dz/2-eps<=zz<=z["height_m"]-dz/2+eps)


def blade_engaged(r,n):
    # Blade-local frame. The tapered edge reaches y=-48 mm. A tortilla has
    # radius 42.75 mm. A positive overlap along insertion is insufficient
    # without lateral alignment and the lower surface staying above the tip.
    d=relative(r,n,BLADE)
    R=r["rot"][BLADE]
    x,y,z=[sum(R[j][k]*d[j] for j in range(3)) for k in range(3)]
    return (abs(x)<=.03 and -.08075<=y<=.036 and .002<=z<=.018
            and hit(r,n,GRIDDLE)>0 and angle(r,BLADE)<=15)


def first_support_path(r,pid,slot,pieces,items):
    """A chunk may land on another chunk inside its own bowl."""
    if not contained(r,pid,items[pid],slot):
        return None
    in_zone={p for p in pieces if contained(r,p,items[p],slot)}
    paths={slot:[slot]}
    while in_zone:
        found={p:[p]+path for p in sorted(in_zone) for node,path in paths.items() if hit(r,p,node)>0}
        if not found:
            break
        if pid in found:
            return found[pid]
        paths.update(found)
        in_zone-=set(found)
    return None


def supports(rows,zone,group,hz):
    # Allow intermittent contacts but require a path in each 200 ms interval.
    cells=round(.2*hz)
    for i in range(len(rows)-cells+1):
        edges=set().union(*(contacts(r) for r in rows[i:i+cells]))
        base={zone}
        while True:
            linked={p for p in group if p not in base and any((p,b) in edges for b in base)}
            if not linked:
                break
            base|=linked
        if not set(group)<=base:
            return False
    return True


def transfers(key,rows,items,hz,tail):
    pieces,zones,src,tool,rest,tools=layout(key)
    summary={}
    assigned={z:[] for z in zones}
    for pid in pieces:
        origin=rows[0]["xyz_m"][pid]
        start=instant(rows[:hz//2+1],lambda r:hit(r,pid,src)>0)
        under=None
        lifted=None
        carried=None
        placed=None
        path=None
        peak=0.
        options=[z for z in zones if all(contained(r,pid,items[pid],z) for r in tail)]
        slot=options[0] if len(options)==1 else None
        if slot:
            assigned[slot].append(pid)
        if start is not None:
            under=(instant(rows,lambda r:r["time_s"]>=start and blade_engaged(r,pid))
                   if key==MAIZE else start)
        if under is not None:
            for r in rows:
                t=r["time_s"]
                if t<=under:
                    continue
                xyz=r["xyz_m"][pid]
                force=hit(r,pid,tool)*hz
                peak=max(peak,force)
                if force>.005 and xyz[2]-origin[2]>=.02 and (key==MAIZE or xyz[2]-r["xyz_m"][src][2]>=.119):
                    if lifted is None:
                        lifted=t
                    elif math.dist(xyz[:2],origin[:2])>=.05 and carried is None:
                        carried=t
                if carried is not None and t>carried and slot:
                    path=first_support_path(r,pid,slot,pieces,items)
                    if path:
                        placed=t
                        break
        summary[pid]=dict(source_s=start,under_s=under if key==MAIZE else None,lift_s=lifted,
                          carry_s=carried,receiver_contact_s=placed,support_path=path,final_zone=slot,
                          max_carrier_interval_mean_N=round(peak,5),
                          max_rise_mm=round(1000*max(r["xyz_m"][pid][2]-origin[2] for r in rows),2))
    supported={z:bool(group) and supports(tail,z,group,hz) for z,group in assigned.items()}
    counts={z:dict(Counter(items[n]["source"] for n in group)) for z,group in assigned.items()}
    target={"corn tortilla":3} if key==MAIZE else {"potato":4,"carrot":4}
    report={}
    report["reset_support"]=measured(all(v["source_s"] is not None for v in summary.values()))
    if key==MAIZE:
        report["edge_under"]=measured(all(v["under_s"] is not None for v in summary.values()))
    report["loaded_lift"]=measured(all(v["carry_s"] is not None for v in summary.values()),
                                   lifted=sum(v["lift_s"] is not None for v in summary.values()),
                                   carried=sum(v["carry_s"] is not None for v in summary.values()))
    report["served"]=measured(all(count==target for count in counts.values()) and
                               all(supported.values()) and all(v["receiver_contact_s"] is not None
                               for v in summary.values()),counts=counts,support=supported)
    return report,summary


def maize_checks(rows,hz,tail,transfers):
    out={}
    served=[v["receiver_contact_s"] for v in transfers.values()]
    latest=max((t for t in served if t is not None),default=0)
    scrape={c:instant(rows,lambda r:r["time_s"]>latest and hit(r,c,BLADE)>0) for c in CRUMBS}
    finished=max((t for t in scrape.values() if t is not None),default=latest)
    moved={c:round((rows[-1]["xyz_m"][c][1]-rows[0]["xyz_m"][c][1])*1000,2)
           for c in CRUMBS}
    out["scrape"]=proxy(all(s is not None for s in served+list(scrape.values())) and
                        all(mm>40 for mm in moved.values()),
                        "Missing measured crumb masses and collection volume. Movement only.",
                        blade_contact_s=scrape,travel_y_mm=moved)
    wipe={n:instant(rows,lambda r:r["time_s"]>finished and hit(r,CLOTH,n)*hz>=.05)
          for n in (BLADE,REST)}
    fraction=rows[-1].get("grease_fraction",{})
    out["clean"]=proxy(all(wipe[n] is not None and fraction.get(n,1.)<.08 for n in wipe),
                       "A friction proxy does not measure residual oil mass.",
                       wipe_contact_s=wipe,final_fraction=fraction)
    out["tear"]=missing("Rigid contact hulls do not observe deformation or tearing.")
    out["griddle"]=measured(max(angle(r,GRIDDLE) for r in rows)<=8)
    return out


def soup_checks(rows,hz,tail,transfers):
    out={}
    if not all("liquid_ml" in r for r in rows):
        return {"flow":missing("Missing liquid_ml ledger.")}
    def amounts(r):
        f=r["liquid_ml"]
        return [f["pot"],f["cup"],f["spill"]]+[f["bowls"][z] for z in BOWLS]
    original=amounts(rows[0])
    total=sum(original)
    error=0.
    bad=[]
    gain_order=[]
    submerged_path=0.
    for prev,r in zip(rows,rows[1:]):
        f=r["liquid_ml"]
        old,new=amounts(prev),amounts(r)
        require(all(number(x) and x>=-.001 for x in new),"fluid:volume")
        error=max(error,abs(sum(new)-total))
        diff=[x-y for x,y in zip(new,old)]
        if diff[1]>max(0,-diff[0])+.001 or any(x<-.001 for x in diff[2:]):
            bad.append(r["time_s"])
        for zone,gain in zip(BOWLS,diff[3:]):
            if gain<=.001:
                continue
            outlet=f["outlet_m"]
            z=r["zones"][zone]
            if (gain>max(-diff[1],0)+.001 or
                    math.dist(z["center_m"][:2],outlet[:2])>z["radius_m"] or
                    outlet[2]<=z["center_m"][2] or gain>f["pour_ml"]+.001):
                bad.append(r["time_s"])
            if not gain_order or gain_order[-1]!=zone:
                gain_order.append(zone)
        if f["cup"]>1 and f["outlet_m"][2]<r["xyz_m"][POT][2]+.082:
            p=relative(r,LADLE,POT)
            if max(abs(x) for x in p[:2])<.16:
                submerged_path+=math.dist(prev["xyz_m"][LADLE][:2],r["xyz_m"][LADLE][:2])
    out["stir"]=missing("Motion alone cannot distinguish pickup from mixing the solids.")
    out["stir"]["in_pot_motion_mm"]=round(1000*submerged_path,2)
    out["dip"]=measured(original[0]>=150 and max(original[1:])<.001 and
                        max(r["liquid_ml"]["cup"] for r in rows)>=5)
    out["flow"]=measured(error<=.01 and not bad,drift_ml=error,
                          bad_flow_samples=len(bad),first_bad_s=bad[:1],receivers=gain_order)
    final=amounts(rows[-1])
    out["portions"]=measured(all(min(amounts(r)[3:])>=20 and
                                 max(amounts(r)[3:])-min(amounts(r)[3:])<=10
                                 for r in tail),bowls_ml=final[3:],spill_ml=final[2])
    f=rows[-1]["liquid_ml"]
    out["wash"]=proxy(f["rinse_s"]>=1. and f["remaining_soil"]<=.02 and f["cup"]<=1,
                      "Immersion time and relative film do not measure water volume or soil mass.",
                      immersion_s=f["rinse_s"],relative_soil=f["remaining_soil"],ladle_ml=f["cup"])
    out["counter"]=missing("A cumulative spill is not remaining contamination after wiping.")
    out["pot"]=measured(max(angle(r,POT) for r in rows)<=8)
    return out


def audit(key,rows):
    """Public observer. Validate the unmodified physical actors before aliasing."""
    return _audit(key,rows,validate_stream=True)


def _audit(key,rows,validate_stream):
    """Audit native rows, including failures. Unknown or absent signals stay missing."""
    c=contract(key)
    result=dict(id=key,contract_sha256=c["sha256"],mode="native_partial",
                eligible_for_release=False,physical_verified=False,goal_pass=False,
                stages={},failed=[],partial=[],missing=[],missing_fields=[],calibration_gaps=[])
    try:
        rows=list(rows)
        require(key in NATIVE_KEYS,"unsupported:operation")
        require(len(rows)>=2,"trace:too_short")
        stages=result["stages"]
        if validate_stream:
            from .observers import history
            common,hz,tail=history(key,rows)
            stages.update(common)
            if key in PILOTS and isinstance(rows[0].get("pieces"),dict):
                from .native_material import raw_material
                stages.update(raw_material(key,rows,hz))
        if key in PILOTS+EXTRA:
            if key in PILOTS:
                from .profiles import pilot_view,pilot_extensions
                rows=pilot_view(key,rows)
                items,actors=native_inventory(key,rows)
            else:
                actors=set(rows[0]["rot"])
            more,hz,tail=diagnostics(key,rows,actors)
            for name,value in more.items():
                if name in stages:
                    stages["stream_"+name]=stages[name]
                stages[name]=value
        if key not in PILOTS:
            extra,gaps=domain(key,rows,hz,tail)
            stages.update(extra)
            result["calibration_gaps"]=list(gaps)
        else:
            report,summary=transfers(key,rows,items,hz,tail)
            result["items"]=summary
            stages.update(report)
            if key==MAIZE:
                stages.update(maize_checks(rows,hz,tail,summary))
                result["missing_fields"]=["blade_oil_g","rest_oil_g","largest_tear_mm",
                                          "crumbs_collected_g","crumb_collection_zone_m"]
            else:
                stages.update(soup_checks(rows,hz,tail,summary))
                result["missing_fields"]=["stir_path_mm with mixing response","wash_ml","ladle_soil_g",
                                          "counter_ml","cloth contact and travel"]
            _,_,_,tool,rest,_=layout(key)
            max_tilt=max(angle(r,tool) for r in tail)
            hits=sum(hit(r,tool,rest)>0 for r in tail)
            clearance=[round(1000*x,3) for x in relative(rows[-1],tool,rest)]
            stages["park"]=proxy(hits>=.6*len(tail) and max_tilt<=8 and
                                 math.hypot(*clearance[:2])<=15,
                                 "Measured tool support and origin offset. Need collision surface gap.",
                                 support_samples=hits,tail_samples=len(tail),max_tilt_deg=max_tilt,
                                 tool_minus_rest_mm=clearance)
            result["missing_fields"].append("rest_gap_mm from collision surfaces")
            pilot_extensions(key,rows,hz,tail,result)
            from .physical import extra_checks
            extra_checks(key,rows,hz,result)
        for name,stage in stages.items():
            if stage["status"]!="pass":
                result[{"fail":"failed","partial":"partial","missing":"missing"}[stage["status"]]].append(name)
        result["observed_checks_pass"]=not result["failed"] and not result["missing"]
        result["missing_fields"]=[f for f in result["missing_fields"]
                                  if not all(number(r.get("metrics",{}).get(f)) for r in rows)]
        if key in PILOTS and not result["missing"]:
            result["calibration_gaps"].extend(result["missing_fields"])
            result["missing_fields"]=[]
        for name in result["partial"]:
            reason=stages[name].get("gap")
            if reason and reason not in result["calibration_gaps"]:
                result["calibration_gaps"].append(reason)
    except (KeyError,ValueError,TypeError,IndexError,AttributeError,ArithmeticError,StopIteration) as exc:
        result.update(error="schema:"+str(exc),observed_checks_pass=False)
        result["failed"].append("schema")
    return result


def audit_file(key,path):
    path=Path(path)
    if path.is_dir():
        path=path/"trace.jsonl.gz"
        if not path.exists():
            path=path.with_suffix("")
    reader=gzip.open if path.suffix==".gz" else open
    try:
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        with reader(path,"rt",encoding="utf-8") as stream:
            result=audit(key,[json.loads(line,object_pairs_hook=unique) for line in stream])
        result["trace_sha256"]=digest
    except (ValueError,EOFError,OSError) as exc:
        result=dict(id=key,error="read:"+str(exc),failed=["read"],goal_pass=False,
                    eligible_for_release=False,physical_verified=False)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces",type=Path,required=True,help="Existing parent of ID/trace.jsonl.gz")
    parser.add_argument("--keys",nargs="+",choices=NATIVE_KEYS,default=list(NATIVE_KEYS))
    parser.add_argument("--out",type=Path,help="Existing independent parent, new ID directories only")
    args=parser.parse_args()
    if args.out and not args.out.is_dir():
        parser.error("--out must exist")
    failed=False
    for key in args.keys:
        data=audit_file(key,args.traces/key)
        failed|=bool(data["failed"])
        if args.out:
            dest=args.out/key
            dest.mkdir()
            with (dest/"native_checks.json").open("x",encoding="utf-8") as stream:
                json.dump(data,stream,allow_nan=False,indent=2)
                stream.write("\n")
        else:
            print(json.dumps(data,allow_nan=False))
    return int(failed)


if __name__=="__main__":
    raise SystemExit(main())
