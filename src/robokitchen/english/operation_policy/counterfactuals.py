"""Mutate recorded *observations* in memory. No rerender or trajectory claim."""
import argparse
import gzip
import json
from pathlib import Path
from .native import _audit,layout,PILOTS
from .__main__ import unique


def review(key,rows):
    from .profiles import pilot_view
    # Exercise one domain rule per intervention. Full raw signal checks are
    # performed independently on the original before contact aliases collapse.
    def audit(key,view):
        return _audit(key,view,validate_stream=False)
    rows=pilot_view(key,rows)
    result=audit(key,rows)
    if "error" in result:
        raise ValueError(result["error"])
    base=result["stages"]
    pieces,zones,source,tool,rest,tools=layout(key)
    first=pieces[0]
    cases={}

    def run(name,observations,target):
        report=audit(key,observations)
        before=base[target]["status"]
        after=report["stages"].get(target,{}).get("status")
        # Never reward an existing failure or an exception.
        outcome=("inconclusive" if before!="pass" else
                 "rejected" if after=="fail" else "escaped")
        cases[name]=dict(target=target,before=before,after=after,outcome=outcome)

    def retime(src,dst):
        return dict(src,time_s=dst["time_s"],sim_s=dst["sim_s"])
    run("idle",[retime(rows[0],r) for r in rows],"loaded_lift")
    run("early_stop",rows[:max(2,len(rows)//3)],"served")
    run("reverse_order",[retime(p,r) for p,r in zip(reversed(rows),rows)],"reset_support")
    # Leave all other evidence and even the original phase labels in place.
    # Freeze every tracked body except the implement.
    single=[dict(r,xyz_m=dict(rows[0]["xyz_m"],**{tool:r["xyz_m"][tool]})) for r in rows]
    run("one_mover",single,"loaded_lift")
    no_contact=[dict(r,contacts_Ns={k:v for k,v in r["contacts_Ns"].items()
                                  if set(k.split("/"))!={first,tool}}) for r in rows]
    run("one_contact_path_removed",no_contact,"loaded_lift")
    changed=list(rows)
    last=rows[-1]
    end=last["xyz_m"][first]
    # Move the edge of one piece just outside its closest landing region.
    z=min(zones,key=lambda x:abs(last["zones"][x]["center_m"][0]-end[0])+
          abs(last["zones"][x]["center_m"][1]-end[1]))
    meta=next(p for p in last["pieces"] if p["id"]==first)
    region=last["zones"][z]
    radius=region["radius_m"] if "radius_m" in region else .5*region["inside_m"][0]
    x=region["center_m"][0]-radius+meta["dimensions_m"][0]*.5-.002
    changed[-1]=dict(last,xyz_m=dict(last["xyz_m"],**{first:[x,*end[1:]]}))
    run("edge_outside_by_2mm",changed,"served")
    # Contact support, load cap and pose checks target independent subclaims.
    unsupported=[dict(r,contacts_Ns={k:v for k,v in r["contacts_Ns"].items()
        if first not in k.split("/")} ) if r["time_s"]>=rows[-1]["time_s"]-1.01
        else r for r in rows]
    run("missing_terminal_support",unsupported,"served")
    load_index=next((i for i,r in enumerate(rows) if r.get("load")),None)
    if load_index is not None:
        import copy
        overload=list(rows)
        altered=copy.deepcopy(rows[load_index])
        force=altered["load"].get("items",[altered["load"]])[0]
        force["peak_N"]=force["cap_N"]+.1
        overload[load_index]=altered
        run("over_cap",overload,"bounded_assist")
    jump=list(rows)
    pose=rows[1]["xyz_m"][first]
    jump[1]=dict(rows[1],xyz_m={**rows[1]["xyz_m"],first:[pose[0]+.51,*pose[1:]]})
    run("teleport",jump,"continuity")
    if "oil_ledger" in base:
        spot=list(rows)
        spot[1]=dict(rows[1],grease_g={**rows[1]["grease_g"],"StoneRest":0.})
        run("vanished_oil",spot,"oil_ledger")
        dropped=[dict(r,contacts_Ns={k:v for k,v in r["contacts_Ns"].items()
                       if set(k.split("/"))!={"Crumb1","Catch"}}) for r in rows]
        run("crumb_without_receiver",dropped,"scrape")
    if "thermal_ledger" in base:
        missed=list(rows)
        missed[-1]=dict(last,heat={**last["heat"],"stored_J":last["heat"]["stored_J"]+4.5})
        run("thermal_drift",missed,"thermal_ledger")
    if "wipe_motion" in base:
        clean=[dict(r,contacts_Ns={k:v for k,v in r["contacts_Ns"].items()
                  if set(k.split("/"))!={"CounterCloth","Worktop0_shape"}}) for r in rows]
        run("wiping_without_contact",clean,"wipe_motion")
    if "hydrostatic_ledger" in base:
        bad=list(rows)
        index=next(i for i,r in enumerate(rows) if r["hydrostatics"]["upward_Ns"])
        h=rows[index]["hydrostatics"]
        values=dict(h["upward_Ns"])
        values[next(iter(values))]+=.001
        bad[index]=dict(rows[index],hydrostatics=dict(h,upward_Ns=values))
        run("buoyancy_impulse_mismatch",bad,"hydrostatic_ledger")
    labels=audit(key,[dict(r,phase="success",progress=1.,reward=100) for r in rows])
    return dict(id=key,observational_mutations=cases,
                label_independent=labels==result,
                eligible_for_release=False,physical_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("key",choices=PILOTS)
    p.add_argument("trace",type=Path)
    args=p.parse_args()
    read=gzip.open if args.trace.suffix==".gz" else open
    with read(args.trace,"rt",encoding="utf-8") as stream:
        data=review(args.key,[json.loads(line,object_pairs_hook=unique) for line in stream])
    print(json.dumps(data,ensure_ascii=False))
    return int(not data["label_independent"] or any(
        x["outcome"]!="rejected" for x in data["observational_mutations"].values()))


if __name__=="__main__":
    raise SystemExit(main())
