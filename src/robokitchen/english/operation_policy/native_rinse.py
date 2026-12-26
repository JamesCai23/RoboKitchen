"""Replay the two rinse fixtures, and the spinner's separate fluid ledger."""
from math import atan2, cos, dist, exp, hypot, pi, sin, tau
from .observers import (applied, contact, elapsed, gripped, impulse, inclination,
                        local, supported, test, xyz)
from .scoring import require


def lots_for(key, stock):
    lots={}
    for n in sorted(stock):
        if key=="01P":
            lot="courgette"+("2" if n.startswith("Baton") else "1")
        elif key=="07P":
            if n.startswith(("Root","Spear")):
                lot="stalk"+n[-1]
            else:
                lot="carrot"+("1" if "0" in n.split("_")[0] else "2")
        elif n.startswith("Round"):
            lot="cucumber"+str(int(n[5])+1)
        elif key=="08P":
            lot="Tomato"+n[4:].split("_")[0]
        else:
            lot="pear"+n.split("_")[0][-1]
        lots.setdefault(lot,[]).append(n)
    return lots


def spray(key, rows, hz, tail, stock, tools):
    """Pin each stock body to its source lot. Only seated sinks can spray."""
    require(hz==20,"spray:sample_period")
    lots=lots_for(key,stock)
    doses={lot:[0.,0.] for lot in lots}
    rinsed=dict.fromkeys(tools,0.)
    last_tool_cut=dict.fromkeys(tools,-1)
    clean_after_cut=dict.fromkeys(tools,0.)
    delivered=[0.,0.]
    pool=[0.,0.]
    drain=0.
    contaminated=mixed=premature=wrong_order=0
    error=0.
    clean_peak_g=0.
    first_cut=len(rows)
    for k,r in enumerate(rows):
        m=r["metrics"]
        active=set()
        for j,(basket,sink) in enumerate((("PreBasket","FirstSink"),("FinishBasket","SecondSink"))):
            if j==1 and key!="08P":continue
            batches={lot for lot,names in lots.items() if any(impulse(r,n,basket)>1e-6 for n in names)}
            utensils={n for n in tools if impulse(r,n,basket)>1e-6}
            seated=impulse(r,basket,sink)>.01
            volume=204./hz if seated and (batches or utensils) else 0.
            if j==1:
                if impulse(r,"PreBasket",sink)>0:contaminated+=1
                if any(doses[lot][0]<5. for lot in batches):wrong_order+=1
                if volume:
                    clean_peak_g=max(clean_peak_g,sum(r["mass_g"][n] for lot in batches
                                                      for n in lots[lot]))
            if volume:
                per=volume/(len(batches)+len(utensils))
                for lot in batches:doses[lot][j]+=per
                for n in utensils:
                    rinsed[n]+=per
                    if last_tool_cut[n]>=0:clean_after_cut[n]+=per
                active|=batches
            delivered[j]+=volume
            pool[j]+=volume
            removed=min(pool[j],.77*204./hz)
            pool[j]-=removed
            drain+=removed
            error=max(error,abs(m["rinse_flow_ml_s"][j]-volume*hz),
                      abs(m["in_sink_ml"][j]-pool[j]))
        if key=="10P" and len({s.rstrip("0123456789") for s in active})>1:mixed+=1
        for tool in tools:
            if any(impulse(r,n,tool)>.0001 for n in stock):
                first_cut=min(k,first_cut)
                last_tool_cut[tool]=k
                clean_after_cut[tool]=0.
                if min(map(sum,doses.values()))<7. or (key=="08P" and
                        min(q[1] for q in doses.values())<3.):premature+=1
        require(set(m["rinse_by_lot_ml"])==set(lots) and set(m["knife_rinse_ml"])==set(tools),
                "spray:unknown_lot_or_tool")
        grit0,scale=(.84,6.) if key=="08P" else (.115,5.1)
        grit=grit0*sum(exp(-sum(q)/scale) for q in doses.values())/len(lots)
        error=max(error,abs(drain-m["drain_ml"]),abs(sum(delivered)-drain-sum(pool)),
                  abs(sum(delivered)-m["wash_ml"]),abs(grit-m["grit_g"]),
                  abs(grit-m["soil_g"]),abs(delivered[0]-m["dirty_rinse_ml"]),
                  abs(delivered[1]-m["clean_rinse_ml"]),
                  max(abs(x-v) for n,q in doses.items() for x,v in zip(q,m["rinse_by_lot_ml"][n])),
                  max(abs(m["knife_rinse_ml"][n]-v) for n,v in rinsed.items()))
    out={
        "spray_ledger":test(error<.001 and sum(pool)<1.,peak_error=error,
                            drain_ml=drain,retained_ml=sum(pool),inlet_ml=delivered),
        "stock_wash":test(min(map(sum,doses.values()))>=15. and
                 grit<=(.01 if key=="08P" else .02) and premature==0 and first_cut<len(rows),
                 dirty_cut_frames=premature,earliest_cut_s=elapsed(rows,first_cut),
                 final_grit_g=grit,dose_by_lot_ml=doses)
    }
    if key=="08P":
        out["separate_sinks"]=test(delivered[0]>=250. and delivered[1]>=200. and
            min(min(q) for q in doses.values())>5. and clean_peak_g>=150. and
            not wrong_order and not contaminated,dirty_ml=delivered[0],clean_ml=delivered[1],
            clean_peak_g=clean_peak_g,skipped_first=wrong_order,crossed=contaminated)
    elif key=="10P":
        totals={s:sum(sum(v) for n,v in doses.items() if n.startswith(s))
                for s in ("pear","cucumber")}
        out["separate_lots"]=test(not mixed and min(totals.values())>=100.,
                                  mixed_frames=mixed,per_kind_ml=totals)
    elif key=="01P":
        residue=.165*exp(-min(clean_after_cut.values())/24.)
        seated=all(abs(x-.119*(2*i-1))<=.005 and abs(y)<=.01 and -.001<=z<=.007
             and inclination(r,tool)<3. and any(contact(r,tool,seat)
             for seat in ("KnifeRack","PrepStation"))
             for i,tool in enumerate(sorted(tools)) for r in tail
             for x,y,z in [local(r,tool,"KnifeRack")])
        out["clean_knife"]=test(min(clean_after_cut.values())>=50. and residue<=.02
            and abs(residue-m["knife_residue_g"])<.0001,
            rinse_after_cut_ml=clean_after_cut,residual_g=residue)
        out["dock_knife"]=test(seated,minimum_insertion_mm=min(
            52.-1000.*local(r,tool,"KnifeRack")[2] for r in tail for tool in tools))
    return out


def spinner_rpm(now,before):
    """Signed z-axis angular speed from consecutive rotation matrices."""
    def dot(i):
        return sum(a*b for a,b in zip(now[i],before[0]))
    return atan2(dot(1),dot(0))*20.*60./tau


def spin(rows, hz, tail):
    require(hz==20,"spinner:sample_period")
    baskets=[tuple("Leaf"+s+str(i) for i in range(8)) for s in "ab"]
    leaves=baskets[0]+baskets[1]
    require(set(rows[0]["pieces"])==set(leaves) and
            all(abs(p["mass_g"]-9.4)<.01 for p in rows[0]["pieces"].values()),
            "spinner:leaf_identity")
    pull=[0.,0.]
    plucked=[None,None]
    water=dict.fromkeys(leaves,0.)
    washed=water.copy()
    tear=pool=used=drain=runoff=error=0.
    peak_rpm=[0.,0.]
    lengths=[0,0]
    best=[0,0]
    first=[None,None]
    between=None
    installed_error=0
    contaminated=0
    last=rows[0]["rot"]["basket"]
    for k,r in enumerate(rows):
        m=r["metrics"]
        loads={p["body"]:p["net_N"] for p in applied(r)}
        for i,group in enumerate(baskets):
            if all(n in loads for n in group) and sum(impulse(r,n,"Station") for n in group)>.001:
                force=sum(max(0.,cos(j*pi/4)*loads[n][0]+sin(j*pi/4)*loads[n][1])
                          for j,n in enumerate(group))
                pull[i]+=max(0.,force-.376)/hz
                if pull[i]>.055 and plucked[i] is None:plucked[i]=k
            error=max(error,abs(pull[i]-m["pluck_Ns"][i]),
                      abs((7 if plucked[i] is None else 0)-m["attached"][i]))
        rpm=abs(spinner_rpm(r["rot"]["basket"],last))
        last=r["rot"]["basket"]
        omega=rpm*tau/60.
        dx,dy,dz=local(r,"spinner_lid","outer_bowl")
        gap=max(abs(dz-.116),max(abs(dx),abs(dy))-.004)
        closed=impulse(r,"spinner_lid","outer_bowl")>0.
        z=xyz(r,"basket")[2]-xyz(r,"outer_bowl")[2]
        seated=(dist(xyz(r,"basket")[:2],xyz(r,"outer_bowl")[:2])<.012 and abs(z-.008)<.006)
        wet=[n for n in leaves if impulse(r,n,"PreBasket")>0.]
        if wet and impulse(r,"PreBasket","FirstSink")>0.:
            used+=9.2
            for n in wet:
                amount=9.2/len(wet)
                retained=min(2.35-water[n],amount*.172)
                water[n]+=retained
                washed[n]+=amount
                runoff+=amount-retained
        angle=inclination(r,"outer_bowl")*pi/180.
        if dist(xyz(r,"outer_bowl")[:2],xyz(r,"FirstSink")[:2])<.1 and angle>.47*pi:
            removed=min(pool,34.*sin(angle)/hz)
            drain+=removed
            pool-=removed
        contained=set()
        for n in leaves:
            x,y,h=local(r,n,"basket")
            if hypot(x,y)<.101 and .002<=h<=.096:
                contained.add(n)
                if seated and closed and gap<.0025 and omega>5. and impulse(r,n,"basket")>0.:
                    out=water[n]*(1.-exp(-omega*omega*hypot(x,y)*.0075))
                    pool+=out
                    water[n]-=out
            load=max((value for pair,value in r["contacts_Ns"].items()
                      if n in pair.split("/")),default=0.)*hz
            tear+=min(9.4,max(0.,load-6.)*.011)
            error=max(error,abs(water[n]-m["leaves_ml"][n]),
                      abs(washed[n]-m["rinse_leaf_ml"][n]))
        if rpm>=150. and contained and (not seated or not closed or gap>.002):
            installed_error+=1
        if best[0]>=2*hz+1 and between is None and pool<=5. and drain>=10. and rpm<=10.:
            between=k
        for i,group in enumerate(baskets):
            present=contained==set(group)
            if present:peak_rpm[i]=max(rpm,peak_rpm[i])
            if i and present and rpm>=150. and between is None:contaminated+=1
            ready=(present and seated and closed and gap<=.002 and rpm>=150.
                   and plucked[i] is not None and min(washed[n] for n in group)>0.
                   and (i==0 or between is not None))
            lengths[i]=lengths[i]+1 if ready else 0
            if ready and first[i] is None:first[i]=k
            best[i]=max(best[i],lengths[i])
        grit=sum(.015*exp(-v/4.) for v in washed.values())
        error=max(error,abs(used-runoff-drain-pool-sum(water.values())),abs(pool-m["outer_pool_ml"]),
                  abs(tear-m["torn_g"]),abs(used-m["rinse_ml"]),abs(drain-m["drained_ml"]),
                  abs(runoff-m["runoff_ml"]),abs(grit-m["grit_g"]),abs(rpm-m["rpm"]))
    missing=[n for i,g in enumerate(baskets) for n in g if not supported(tail,n,"Box"+"AB"[i],hz)]
    held=[sum(water[n] for n in g) for g in baskets]
    stages={
        "pluck":test(all(x is not None and x>0 for x in plucked),pull_Ns=pull),
        "spin_ledger":test(error<.001 and used>=300. and tear<=2. and grit<=.01,
                           peak_error=error,rinse_ml=used,runoff_ml=runoff,tear_g=tear,grit_g=grit),
        "drain_between":test(between is not None and not contaminated and pool<=5.,
                between_s=elapsed(rows,between) if between is not None else None,
                early_second=contaminated,drained_ml=drain,remaining_ml=pool),
        "lid_during_spin":test(not installed_error,open_spin_frames=installed_error),
        "dry_boxes":test(not missing and max(held)<=1. and not contained and rpm<=5.,
                    unsupported=missing,film_ml=held,basket=sorted(contained))
    }
    for i in range(2):
        stages["spin_"+"ab"[i]]=test(best[i]>=hz*2+1,
            longest_s=max(0,best[i]-1)/hz,peak_rpm=peak_rpm[i],
            first_s=elapsed(rows,first[i]) if first[i] is not None else None)
    return stages,["Grit, tearing and drainage use rigid leaves and a lumped film model."]
