"""Independent replay over observed state only. No controller or Kit imports."""
from collections import Counter, defaultdict
from math import dist, isfinite
from .contracts import GLOBAL as G, contract


class Invalid(ValueError):
    pass


def require(test, error):
    if not test:
        raise Invalid(error)


def number(value):
    return type(value) in (int, float) and isfinite(value)


def vector(v, positive=False):
    return isinstance(v, (tuple, list)) and len(v)==3 and all(
        number(x) and (not positive or 0 < x <= 5.) for x in v)


def bounds(m, check):
    for name, (low, high) in check.items():
        x=m[name]
        if (low is not None and x<low) or (high is not None and x>high):
            return name
    return ""


def inside(row, pid, piece, zone, zones):
    # Session-level world-aligned boxes. Do not use object centres alone.
    xyz=row["xyz_m"]
    return all(abs(pos-ref)+dim*.5 <= size*.5+G["zone_tolerance_m"]
               for pos,ref,dim,size in zip(xyz[pid],xyz[zone],piece["dims_m"],zones[zone]))


def contacts(row):
    edges=set()
    for name,value in row["contacts_Ns"].items():
        require(isinstance(name,str) and name.count("/")==1 and number(value) and value>=0,
                "contact:schema")
        a,b=name.split("/")
        require(a and b and a!=b,"contact:actors")
        if value>=G["contact_min_Ns"]:
            edges.update(((a,b),(b,a)))
    return edges


def inventory(c, first):
    pieces,zones=first["pieces"],first["zones"]
    require(isinstance(pieces,dict) and isinstance(zones,dict),"reset:inventory")
    require(all(isinstance(z,str) and z and vector(size,True) for z,size in zones.items()),
            "reset:zone_size")
    groups=c["groups"]
    require(len(pieces)>=sum(g["min"] for g in groups),"reset:batch_size")
    origins=set()
    for pid,p in pieces.items():
        require(isinstance(pid,str) and pid and pid not in zones and "/" not in pid and
                isinstance(p,dict) and number(p["mass_g"]) and 0.01<=p["mass_g"]<=30000 and
                vector(p["dims_m"],True) and min(p["dims_m"])>=.0005,"reset:piece")
        matches=[g for g in groups if p["kind"]==g["kind"] and p["source"] in g["origins"]]
        require(matches,"reset:unassigned_piece/"+pid)
        origins.add((p["source"],p["kind"]))
        start=matches[0]["start"]
        if start!="-":
            require(inside(first,pid,p,start,zones),"reset:origin/"+pid)
        shape=c["rules"].get("shape_mm",{}).get(p["kind"])
        if shape:
            require(all(lo-1e-6<=1000*x<=hi+1e-6 for x,(lo,hi) in zip(sorted(p["dims_m"]),shape)),
                    "reset:shape/"+pid)
    for group in groups:
        require(group["zone"] in zones,"reset:zone/"+group["zone"])
        # A whole source may supply different cuts. Only require the source
        # somewhere in the order instead of in every cut and destination.
        for origin in group["origins"]:
            require(any(src==origin for src,_ in origins),"reset:source/"+origin)
    if "stock_g" in c["rules"]:
        mass=sum(p["mass_g"] for p in pieces.values())
        stock=first["metrics"][c["rules"]["stock_g"]]
        require(stock*c["rules"]["min_yield"]<=mass<=stock+.01,"reset:yield")
    return pieces,zones


def assign(c,row,pieces,zones):
    """Assign each actor exactly once by shape, provenance and containment."""
    result={}
    bucket=Counter()
    xyz=row["xyz_m"]
    for pid,p in pieces.items():
        choices=[i for i,g in enumerate(c["groups"]) if p["kind"]==g["kind"] and
                 p["source"] in g["origins"] and inside(row,pid,p,g["zone"],zones)]
        require(len(choices)==1,"final:wrong_or_ambiguous_slot/"+pid)
        i=choices[0]
        for other in result:
            require(dist(xyz[pid],xyz[other])>.001,"final:duplicate_location")
        result[pid]=c["groups"][i]["zone"]
        bucket[i]+=1
    for i,g in enumerate(c["groups"]):
        require(bucket[i]>=g["min"] and (g["max"] is None or bucket[i]<=g["max"]),
                "final:count/"+g["kind"]+"/"+g["zone"])
    return result


def support(c,slots,edges):
    """A valid contact path stays inside the same receiver."""
    for zone in set(slots.values()):
        free={p for p,z in slots.items() if z==zone}
        base={zone}
        while free:
            linked={p for p in free if any((p,b) in edges for b in base)}
            require(linked,"final:unsupported/"+zone)
            free-=linked
            if c["rules"].get("direct"):
                require(not free,"final:stacked/"+zone)
            base|=linked


def allocation(c,pieces,slots,m):
    rules=c["rules"]
    masses=Counter()
    counts=Counter()
    for pid,p in pieces.items():
        zone=slots[pid]
        counts[zone,p["kind"]]+=1
        if "compare_g" in rules:
            masses[rules["compare_g"][zone]]+=p["mass_g"]
    for key,mass in masses.items():
        require(abs(mass-m[key])<=2.,"final:scale/"+key)
    if "max_ratio" in rules:
        require(max(masses.values())<=rules["max_ratio"]*min(masses.values())+1e-6,
                "final:unequal_weight")
    if "min_per_colour" in rules:
        red=yellow=0
        for i in "ab":
            r=counts["plate_"+i+"_red","red_strip"]
            y=counts["plate_"+i+"_yellow","yellow_strip"]
            require(r==y,"final:colour_imbalance")
            red+=r
            yellow+=y
        require(min(red,yellow)>=rules["min_per_colour"],"final:short_colour")
    for zone,(a,b) in rules.get("ratios",{}).items():
        require(counts[zone,"floret"]*b==counts[zone,"coin"]*a,"final:ratio/"+zone)
    require(len(pieces)>=rules.get("min_batch",0),"final:short_batch")
    if "max_spread_ml" in rules:
        v=[m[i+"_ml"] for i in "abc"]
        require(max(v)-min(v)<=rules["max_spread_ml"],"final:broth_spread")


def liquid(rows,rules):
    """09E. Volumes are net broth. Wash water is recorded separately."""
    fields=["pot_ml","ladle_ml","a_ml","b_ml","c_ml","spill_ml"]
    prior=[rows[0]["metrics"][n] for n in fields]
    total=sum(prior)
    visits=[]
    last_flow=None
    for row in rows[1:]:
        m=row["metrics"]
        current=[m[n] for n in fields]
        require(min(current)>=0 and abs(sum(current)-total)<=rules["max_flow_error_ml"],
                "flow:balance")
        delta=[v-p for v,p in zip(current,prior)]
        require(all(d>=-0.05 for d in delta[2:]),"flow:reversed")
        require(delta[1]<=max(0,-delta[0])+.05,"flow:source")
        deposited=sum(delta[2:5])
        if deposited>.05:
            # A brim-full ladle starts spilling early in a continuous tip.
            # Require a real tilt during the pour and a 15-degree peak per visit.
            pitch=abs(m["ladle_pitch_deg"])
            require(deposited<=-delta[1]+.05 and pitch>.1,"flow:direct_pour")
            which=[i for i in range(2,5) if delta[i]>.01]
            require(len(which)==1,"flow:multiple_bowls")
            if not visits or which[0]!=visits[-1][0] or row["time_s"]-last_flow>.4:
                visits.append([which[0],pitch])
            visits[-1][1]=max(visits[-1][1],pitch)
            last_flow=row["time_s"]
        prior=current
    require({v[0] for v in visits}=={2,3,4},"flow:missing_bowl")
    require(all(v[1]>=15 for v in visits),"flow:missing_tip")


def stage_windows(c,rows,times,result):
    cursor=1
    for stage in c["ordered"]:
        start=None
        for i in range(cursor,len(rows)):
            if bounds(rows[i]["metrics"],stage["limits"]):
                start=None
            else:
                if start is None:
                    start=i
                if times[i]-times[start]+1e-6>=stage["hold_s"]:
                    result["observed_windows"].append([stage["stage"],times[start],times[i]])
                    cursor=i+1
                    break
        else:
            raise Invalid("order:"+stage["stage"])
    require(times[-1]-times[cursor-1]+1e-6>=c["dwell_s"],"final:insufficient_hold")


def _replay(c,rows,result):
    require(len(rows)>=3,"trace:short")
    require(all(isinstance(r,dict) for r in rows),"trace:schema")
    times=[r["time_s"] for r in rows]
    require(all(number(x) for x in times) and abs(times[0])<=1e-6,"clock:reset")
    hz=min(G["sample_hz"],key=lambda n:abs(times[1]-1/n))
    require(all(abs(t-i/hz)<G["clock_tolerance_s"] for i,t in enumerate(times)),"clock:gap")
    result.update(sample_hz=hz,frames=len(rows),duration_s=times[-1])
    pieces,zones=inventory(c,rows[0])
    actors=set(c["movers"])|set(pieces)|set(zones)
    carrier=c["rules"].get("carrier")
    lifted=set()
    moved=set()
    touched=set()
    contacts_seen=set()
    carried_by_force=set()
    edge_log=[]
    initial=rows[0]["xyz_m"]
    peak=0.
    for i,r in enumerate(rows):
        require(all(f in r for f in G["required_trace"]),"trace:fields")
        require(("sim_s" in r)==("sim_s" in rows[0]),"clock:missing_sim")
        if "sim_s" in r:
            require(number(r["sim_s"]) and
                    abs(r["sim_s"]-rows[0]["sim_s"]-times[i])<=G["clock_tolerance_s"],
                    "clock:sim_mismatch")
        q=r["q"]
        require(isinstance(q,(dict,list,tuple)) and q and
                all(number(x) for x in (q.values() if isinstance(q,dict) else q)),"joints:schema")
        require(r.get("pieces",pieces)==pieces and r.get("zones",zones)==zones,"trace:identity")
        xyz=r["xyz_m"]
        require(isinstance(xyz,dict) and all(a in xyz and vector(xyz[a]) for a in actors),
                "pose:missing")
        require(r["held"] is None or (isinstance(r["held"],str) and r["held"] in xyz),"pose:held")
        require(number(r["drive_N"]) and 0<=r["drive_N"]<=G["force_peak_max_N"],"force:range")
        peak=max(peak,r["drive_N"])
        m=r["metrics"]
        require(isinstance(m,dict) and all(n in m and number(m[n]) for n in c["required_metrics"]),
                "metrics:incomplete_or_nonfinite")
        fail=bounds(m,c["always"])
        require(not fail,"invariant:"+fail)
        if i==0:
            fail=bounds(m,c["initial"])
            require(not fail,"reset:"+fail)
        edges=contacts(r)
        edge_log.append(edges)
        contacts_seen.update(p for p,_ in edges)
        # An airborne vessel loses trivet contact. A moving, bounded fixture
        # may provide the load instead. Still require a real contact elsewhere.
        f=r.get("load") or {}
        load_ids={r.get("aliases",{}).get(j["body"],j["body"]) for j in
                  f.get("items",[f] if f else []) if number(j["peak_N"]) and
                  0<j["peak_N"]<=j["cap_N"]+1e-6 and number(j["work_J"])}
        if i:
            prev=rows[i-1]["xyz_m"]
            for a in actors:
                step=dist(xyz[a],prev[a])
                require(step*hz<=G["speed_max_m_s"]+1e-6,"pose:jump/"+a)
                if a in c["movers"]:
                    if dist(xyz[a],initial[a])>=G["motion_min_m"]:
                        moved.add(a)
                    if step>.0001 and any(p==a for p,_ in edges):
                        touched.add(a)
                    if step>.0001 and a in load_ids and r["drive_N"]>=G["force_min_N"]:
                        carried_by_force.add(a)
        if carrier:
            require(r["held"] not in pieces,"carrier:hand")
            for pid in pieces:
                require(not any((pid,x) in edges for x in ("hand","gripper","finger")),"carrier:hand")
                if (pid,carrier) in edges and xyz[pid][2]>=initial[pid][2]+c["rules"]["lift_m"]:
                    lifted.add(pid)
    touched.update(carried_by_force & contacts_seen)
    result["movers"]=sorted(moved & touched)
    result["peak_drive_N"]=peak
    require(peak>=G["force_min_N"],"force:absent")
    require(set(c["movers"])<=moved & touched,"motion:missing_actor")
    if carrier:
        require(lifted==set(pieces),"carrier:missing_piece")
    if "max_spread_ml" in c["rules"]:
        liquid(rows,c["rules"])
    stage_windows(c,rows,times,result)
    first=len(rows)-1-round(c["dwell_s"]*hz)
    last=rows[-1]["xyz_m"]
    slots=assign(c,rows[-1],pieces,zones)
    for i in range(first,len(rows)):
        r=rows[i]
        require(r["held"] is None and not r.get("held_all") and not r.get("load"),"final:held")
        require(r["drive_N"]<=1e-6 and not r.get("controls"),"final:active_assistance")
        require(all(dist(r["xyz_m"][a],last[a])<=G["settled_excursion_max_m"] for a in actors),
                "final:unsettled")
        fail=bounds(r["metrics"],c["final"])
        require(not fail,"final:"+fail)
        require(assign(c,r,pieces,zones)==slots,"final:slot_drift")
        allocation(c,pieces,slots,r["metrics"])
        window=round(hz*G["support_window_s"])
        edges=set().union(*edge_log[max(first,i-window+1):i+1])
        support(c,slots,edges)
    result["inventory_by_zone"]=dict(Counter(slots.values()))


def score(key,rows):
    """Return replay checks only. This cannot sign off a benchmark task."""
    c=contract(key)
    out=dict(id=key,contract_sha256=c["sha256"],goal_pass=False,failed=[],
             observed_windows=[],eligible_for_release=False,physical_verified=False,
             assessment="unverified input, observation checks only")
    try:
        from .worker import normalize
        _replay(c,normalize(list(rows),task_id=key),out)
    except Invalid as error:
        out["failed"].append(str(error))
    except (KeyError,IndexError,AttributeError,TypeError,OverflowError,ValueError) as error:
        out["failed"].append("schema:"+str(error))
    else:
        out["goal_pass"]=True
    return out
