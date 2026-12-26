"""Reconstruct each real cut from tool/stock/board contacts and cell topology.

No credit comes from a 'released', 'registered', 'joined_cuts' or phase flag.
The physical depth model is a calibrated-resistance *proxy*, not a soft body.
"""
from math import dist
from .observers import (applied, contact, elapsed, first, gripped, impulse, local,
                        point, supported, test, xyz)
from .scoring import require


CUT_TASKS=("01P","02E","03E","04E","04P","05E","05P","06P","07P","08P","10P")


def cuts(key,new_table):
    """Pinned source topology. Values are actor, target IDs, lot, depth and pose."""
    jobs={}
    def add(name,targets,lot,mm,actor=None):
        jobs[name]=(actor or name,tuple(targets),tuple(lot),mm/1000.)
    if key in ("03E","04E","05P","10P"):
        for i in range(1 if key=="03E" else 2):
            count,height={"03E":(12,46),"04E":(8,68),"05P":(8,58),"10P":(6,59)}[key]
            pieces=["Slice%d_%02d"%(i,j) for j in range(count)]
            core="Core"+str(i)
            whole=pieces+[core]
            add("Scoop"+str(i),[core],whole,height,"Scoop0" if new_table else None)
            add("WedgeKnife"+str(i),pieces,whole,height,"WedgeKnife0" if new_table else None)
    if key in ("01P","02E","05E","06P","08P","10P"):
        for i in range(1 if key in ("01P","02E") else 2):
            count={"01P":12,"02E":12,"05E":8,"06P":9,"08P":8,"10P":8}[key]
            diam={"01P":43,"05E":56}.get(key,34)
            pieces=["Round%d_%02d"%(i,j) for j in range(count)]
            if key not in ("08P","10P"):
                pieces=["End%d_0"%i]+pieces+["End%d_%d"%(i,count+1)]
            if key=="05E" and new_table:
                for j in range(1,len(pieces)):
                    add("aubergine%d_%d"%(i+1,j),pieces[j-1:j+1],pieces,diam,"Knife0")
            else:add("Knife"+str(i),pieces,pieces+(["Ribbon0"] if key=="02E" else []),diam)
    if key in ("01P","02E","07P"):
        for i in (range(2) if key=="07P" else [1]):
            rank,depth={"01P":(2,20.8),"02E":(4,30.6),"07P":(2,19)}[key]
            pieces=["Baton%d_%d%d"%(i,j,k) for j in range(rank) for k in range(4)]
            pieces.extend("BatonEnd%d_%d"%(i,j) for j in range(2))
            lot=pieces+(["Ribbon"+str(i)] if key!="01P" else [])
            add("Knife"+str(i),pieces,lot,depth)
            if key!="01P":
                add("Peeler"+str(i),["Ribbon"+str(i)],lot,depth+2.7)
        if key=="02E":add("Peeler0",["Ribbon0"],jobs["Knife0"][2],36.7)
    if key=="04P":
        for i in range(2):
            p=["Sample"+str(i),"Remainder"+str(i)]
            add("PortionKnife"+str(i),p,p,30.)
    if key=="06P":
        for i in range(2):
            p=["Floret%d_%d"%(i,j) for j in range(9)]
            add("BranchKnife"+str(i),p,p,27.)
    if key=="07P":
        for i in range(2):
            p=[n+str(i*4+j) for j in range(4) for n in ("Spear","Root")]
            add("Trimmer"+str(i),p,p,14.)
    if key=="08P":
        p=["Half%d_%d"%(i,j) for i in range(12) for j in range(2)]
        add("CherryKnife",p,p,26.)
    return jobs


def center(key,job,peninsula):
    """Pinned centre of each slot relative to its rigid preparation station."""
    if job=="CherryKnife":return 0.,.056
    if job.startswith("aubergine"):
        index,j=job[len("aubergine"):].split("_")
        return (int(index)-1.5)*.226+(int(j)-5)*.014,-.03
    i=int(job[-1])
    if key in ("01P","02E"):return (i-.5)*.238,-.022
    if key=="03E":return 0.,-.018
    if key in ("04E","05P"):return (i-.5)*.23,-.018
    if key=="04P":return (.5-i)*.248-.012,-.027
    if key=="05E":return (i-.5)*.226,-.03
    if key=="07P":
        return ((i-.5)*.231-.061,.061) if job.startswith("Trimmer") else ((i-.5)*.231,-.103)
    if job.startswith("BranchKnife"):return (i-.5)*.231,.064
    if job.startswith(("WedgeKnife","Scoop")):return (i-.5)*.23,.075
    return (i-.5)*.231,-.104


def physical_jobs(key,actors):
    """Distinct stroke IDs can share one implement of the same shape."""
    peninsula=key in ("05P","05E") and "PrepStation" not in actors
    reuse=peninsula or (key=="04E" and "Scoop1" not in actors)
    jobs=cuts(key,reuse)
    if key in ("06P","07P","08P","10P") and "Knife1" not in actors:
        for name,(tool,targets,lot,depth) in jobs.items():
            first=tool[:-1]+"0"
            if tool.endswith("1") and first in jobs:
                jobs[name]=(first,targets,lot,depth)
    return jobs


def whole_courgettes(rows,cut_times):
    """Measure separation at every neighbouring cut face until physical release."""
    pieces=["End0_0"]+["Round0_%02d"%j for j in range(12)]+["End0_13"]
    spans=[("Knife0",a,b,(.012,0.,0.)) for a,b in zip(pieces,pieces[1:])]
    for i in range(2):
        for j in range(4):
            if i==j==0:continue
            left="Baton1_0%d"%(j if i else j-1)
            right="Baton1_%d%d"%(i,j)
            spans.append(("Knife1",left,right,(0.,0.,.0104) if i else (0.,.0104,0.)))
        spans.append(("Knife1","Baton1_01","BatonEnd1_%d"%i,((2*i-1)*.081,.0052,.0052)))
    peak=error=0.
    worst=None
    seen=0
    for frame,r in enumerate(rows):
        gap=0.
        for tool,a,b,d in spans:
            if frame>=cut_times[tool][1]:continue
            x=point(r,a,[v/2 for v in d])
            y=point(r,b,[-v/2 for v in d])
            gap=max(gap,1000.*dist(x,y))
            seen+=1
            if gap>peak:
                peak=gap
                worst=dict(time_s=r["time_s"],faces=[a,b])
        if "joint_gap_mm" in r["metrics"]:
            error=max(error,abs(gap-r["metrics"]["joint_gap_mm"]))
    return test(seen>0 and peak<3. and error<1.e-5,max_aperture_mm=peak,
                measurement_error_mm=error,sampled=seen,worst=worst)


def replay_cuts(key,rows,hz):
    a=rows[0]
    peninsula=key in ("05P","05E") and "PrepStation" not in a["rot"]
    jobs=physical_jobs(key,a["rot"])
    require(all(tool in a["rot"] for tool,*_ in jobs.values()),"cut:untracked_implement")
    require(set(jobs)==set(a["metrics"]["cutting"]),"cut:unknown_tool_topology")
    names=set().union(*(j[2] for j in jobs.values()))
    require(all(n in a["mass_g"] and n in a["rot"] and a["mass_g"][n]>.01 for n in names),
            "cut:stock_missing")
    cuts_done={}
    press={}
    violations=[]
    for name,(tool,targets,lot,depth) in jobs.items():
        slot=center(key,name,peninsula)
        position_tolerance=(.005 if key=="05E" else .010) if peninsula else .011
        initial=a["metrics"]["enabled_bonds"][name]
        require(initial>0,"cut:initial_bonds/"+name)
        weight=sum(a["mass_g"][n] for n in lot)*.00981
        started=ended=len(rows)
        count=0
        force_error=0.
        best=0.
        estimate=0.
        nonphysical=False
        previous=initial
        for i,r in enumerate(rows):
            data=r["metrics"]["cutting"][name]
            bonds=r["metrics"]["enabled_bonds"][name]
            if (r.get("cut_actors") and r["cut_actors"].get(name)!=tool) or bonds>previous or bonds<0:
                nonphysical=True
            edge=sum(impulse(r,tool,n) for n in targets)*hz
            if key=="04P":
                pack="ChickenPack"+"AB"[int(name[-1])]
                load=min(impulse(r,"Board",pack),sum(impulse(r,n,pack) for n in lot))*hz
            else:
                load=sum(impulse(r,"Board",n) for n in lot)*hz
            force=max(0.,min(edge,load-weight))
            best=max(best,force)
            force_error=max(force_error,abs(data["contact_N"]-edge),abs(data["support_N"]-load),
                            abs(data["down_N"]-force))
            if peninsula:
                x,y,z=[a-b for a,b in zip(xyz(r,tool),(1.901,-.092,.953))]
            else:
                x,y,z=local(r,tool,"PrepStation")
            z-=.016
            error=dist((x,y),slot)
            if abs(data["edge_m"]-z)>.0001 or abs(data["xy_error_m"]-error)>.0001:
                nonphysical=True
            if (force>=3.5 and abs(z-depth)<.013 and r["rot"][tool][2][2]>.966
                    and gripped(r,tool) and ended==len(rows) and error<position_tolerance):
                started=min(i,started)
                count+=1
                estimate=min(depth,estimate+min(.106,(force-2.25)*.016)/hz)
            if bonds<previous:
                if bonds or estimate<depth-.00005 or z<=depth+(.026 if peninsula else .028) or edge>=.03:
                    nonphysical=True
                ended=i
            if abs(data["fracture_m"]-estimate)>.00005 or data["fracture_m"]<-.000001:
                nonphysical=True
            previous=bonds
        cuts_done[name]=(started,ended)
        if (not 0<started<ended<len(rows) or force_error>.001 or previous!=0 or
            estimate<depth-.00005 or nonphysical):
            violations.append(name)
        press[name]=dict(actor=tool,contact_start_s=elapsed(rows,started),
            separated_s=elapsed(rows,ended),pressed_frames=count,
            peak_down_N=best,peak_force_error_N=force_error,
            max_supported_depth_mm=estimate*1000.,expected_depth_mm=depth*1000.)
    wrong_order=[]
    for first_job,(start,end) in cuts_done.items():
        for parent,child in (("Scoop","WedgeKnife"),("Peeler","Knife")):
            if first_job.startswith(parent):
                after=child+first_job[len(parent):]
                if after in cuts_done and end>=cuts_done[after][0]:wrong_order.append((first_job,after))
    for tool in sorted({j[0] for j in jobs.values()}):
        intervals=sorted(cuts_done[n] for n in jobs if jobs[n][0]==tool)
        if any(u[1]>=v[0] for u,v in zip(intervals,intervals[1:])):
            wrong_order.append((tool,"overlapped strokes"))
    out={"cut_path":test(not violations,invalid=violations,presses=press),
         "cut_order":test(not wrong_order,wrong=wrong_order)}
    if key=="01P":
        out["whole_before_cut"]=whole_courgettes(rows,cuts_done)
    return out,names,cuts_done


def direct_mass(rows,tail,hz,stock):
    """Read the receiver from the real order bodies, never zone_members."""
    z=rows[-1]
    food={n:p for n,p in z["pieces"].items() if n in stock}
    waste=stock-set(food)-{"Remainder0","Remainder1"}
    mass=z["mass_g"]
    require(all(abs(p["mass_g"]-mass[n])<.01 for n,p in food.items()),"inventory:split_mass")
    assigned={}
    missing=[]
    for n in food:
        places=[i for i in range(2) if supported(tail,n,"Order"+str(i),hz)]
        if len(places)==1:assigned[n]=places[0]
        else:missing.append(n)
    edible=[sum(mass[n] for n,v in assigned.items() if v==i) for i in range(2)]
    uncollected=[n for n in sorted(waste) if not supported(tail,n,"Trimmings",hz)]
    wrong_mass=sum(mass[n] for n in uncollected)
    waste_mass=sum(mass[n] for n in waste)
    return assigned,edible,dict(held_g=waste_mass-wrong_mass,uncollected=uncollected,
        uncollected_g=wrong_mass,total_g=waste_mass,missing=missing)


def tared(rows,hz,assigned,edible):
    """A stable force reading with lids removed must precede transport."""
    out={}
    tare_at=first(rows,lambda r:r.get("tare_g") is not None)
    width=round(.35*hz)
    for i in range(2):
        dish,lid,cell=[n+str(i) for n in ("Order","Cover","Platform")]
        stock=[n for n,v in assigned.items() if v==i]
        def gross(r):
            return impulse(r,dish,cell)*hz*1000./9.81
        sample=round(.5*hz)
        before=rows[max(tare_at-sample,0):tare_at]
        empty=sum(map(gross,before))/len(before) if before else 0.
        mass=rows[0]["mass_g"][dish]
        tare_ok=(tare_at<len(rows) and len(before)==sample and abs(empty-mass)<=2. and
             abs(rows[tare_at]["tare_g"][i]-empty)<.5 and
             all(not applied(r) and not contact(r,dish,lid) and contact(r,dish,cell)
                 and not any(contact(r,dish,n) for n in stock) for r in before))
        best=None
        valid=[]
        rolling=[]
        display_error=cell_error=tare_error=0.
        observed=0
        for j,r in enumerate(rows):
            reading=gross(r)
            rolling.append(reading)
            if len(rolling)>width:rolling.pop(0)
            cell_error=max(cell_error,abs(reading-r["cell_g"][i]))
            if j<tare_at:continue
            tare_error=max(tare_error,abs(r["tare_g"][i]-empty))
            shown=round(max(0.,min(999.,sum(rolling)/len(rolling)-empty)))
            display_error=max(display_error,abs(shown-r["metrics"]["display_g"][i]))
            if (not applied(r) and not contact(r,dish,lid) and contact(r,dish,cell) and
                all(contact(r,dish,n) for n in stock)):
                valid.append(reading)
                if len(valid)>width:valid.pop(0)
                if len(valid)>=width and max(valid)-min(valid)<1.4:
                    best=sum(valid)/width-empty
                    observed+=1
            else:
                valid=[]
        out["display_"+str(i)]=test(display_error<=1. and cell_error<.01 and tare_error<.5
            and tare_at<len(rows),peak_error_g=display_error,raw_cell_error_g=cell_error,
            tare_error_g=tare_error,steady_windows=observed)
        out["net_"+str(i)]=test(tare_ok and best is not None and bool(stock)
             and abs(best-edible[i])<=2. and
             abs(rows[-1]["metrics"]["net_"+"ab"[i]+"_g"]-best)<=2.,
             tare_g=empty,true_tare_g=mass,net_g=best,material_g=edible[i])
    return out
