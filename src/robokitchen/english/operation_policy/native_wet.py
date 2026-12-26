"""Macroscopic water, soil and contact replay for the five wet-station orders."""
from math import dist, exp, hypot, pi
from .observers import (applied, contact, elapsed, first, gripped, impulse, inclination,
                        local, longest, model, peak_travel, point, supported, test, xyz)
from .scoring import require, number
from .liquid_checks import drained, film


def rescue(rows, hz, tail):
    outlet=(.720,.282,.729)
    strainer,colander,cup="BasketStrainer","Colander","ScrapReceiver"
    buttons=["Button"+str(i) for i in range(8)]
    scraps=["Pulp"+str(i) for i in range(3)]
    def seated(r):
        return dist(xyz(r,strainer),outlet)<=.002 and contact(r,strainer)
    def recovered(r,n):
        x,y,z=local(r,n,colander)
        return hypot(x,y) <= .10 and -.002<=z<=.054 and contact(r,n,colander)
    def caught(r,n):
        x,y,z=local(r,n,cup)
        return hypot(x,y) <= .079 and 0.<z<.067 and contact(r,n,cup)
    def clear(r):
        return all(caught(r,n) for n in scraps)
    stopped=first(rows,lambda r:r["basin"]["flow_ml_s"]<=1e-6)
    removed=first(rows,lambda r:xyz(r,strainer)[2]>outlet[2]+.025)
    cleaned=first(rows,clear,removed)
    exercise=longest(rows[cleaned:],lambda r:seated(r) and
        r["basin"]["flow_ml_s"]>=30 and r["basin"]["drain_ml_s"]>=25 and
        r["basin"]["drain_open"]>.95)
    origin=rows[0]["basin"]
    error=rate_err=0.
    valid=True
    for i,r in enumerate(rows):
        b=r["basin"]
        error=max(error,abs(origin["initial_ml"]+b["supplied_ml"]-sum(
            b[n+"_ml"] for n in ("airborne","volume","drained","overflow","missed"))))
        valid &= (b["overflow_ml"]+b["missed_ml"]<=1 and
                  all(number(v) and v>=-1.e-6 for k,v in b.items() if k!="residual_ml"))
        if i:
            prev=rows[i-1]["basin"]
            for cumulative,rate in (("supplied_ml","flow_ml_s"),("drained_ml","drain_ml_s")):
                rate_err=max(rate_err,abs((b[cumulative]-prev[cumulative])*hz-b[rate]))
    recovered_at={n:elapsed(rows,first(rows,lambda r:recovered(r,n))) for n in buttons}
    return {
        "blocked_start":test(seated(rows[1]) and origin["flow_ml_s"]>=20 and
            origin["drain_ml_s"]<=15 and all(contact(rows[1],n,strainer) for n in scraps)),
        "recover_eight":test(stopped<removed<len(rows) and all(
            xyz(rows[0],n)[2] < .91 and recovered_at[n] is not None and
            rows[stopped]["time_s"] < recovered_at[n] < rows[removed]["time_s"] and
            all(recovered(r,n) for r in tail) for n in buttons),colander_s=recovered_at),
        "waste_cup":test(removed<cleaned<len(rows) and all(clear(r) for r in tail),
                        all_held_s=elapsed(rows,cleaned)),
        "drain_test":test(exercise>=1.-1.e-5 and all(seated(r) and
            r["basin"]["flow_ml_s"]<=1e-6 and r["basin"]["depth_mm"]<=3 for r in tail),
            clear_flow_s=exercise),
        "basin_ledger":test(error<.01 and rate_err<.01 and valid,
            mass_error_ml=error,flow_error_ml_s=rate_err)
    },["Drain resistance and residual water film are lumped proxies."]


def filterset(rows,hz,tail):
    jug,funnel,screen,brush,resident="RinseJug","Funnel","FilterDisk","BristleBrush","RackResident"
    def seating(r):
        return dist(local(r,screen,funnel),(0.,0.,.054))
    off=first(rows,lambda r:seating(r)>.025)
    scrub=first(rows,lambda r:contact(r,screen,brush),off)
    reseat=first(rows,lambda r:seating(r)<=.001 and contact(r,screen,funnel),scrub)
    test_s=longest(rows[reseat:],lambda r:seating(r)<=.001 and contact(r,screen,funnel)
          and r["metrics"]["test_in_ml_s"]>=25 and r["metrics"]["test_out_ml_s"]>=23)
    pulp=rows[0]["metrics"]["screen_pulp_g"]
    soil=rows[0]["metrics"]["jug_residue_g"]
    work=0.
    max_pulp_error=balance=flow_error=0.
    wash=rows[-1]["water_ledger"]
    physical=True
    for a,b in zip(rows,rows[1:]):
        wa,wb=a["water_ledger"],b["water_ledger"]
        ma,mb=a["metrics"],b["metrics"]
        f=impulse(b,screen,brush)*hz
        if f>.01:
            def shift(r):return [x-y for x,y in zip(xyz(r,brush)[:2],xyz(r,screen)[:2])]
            work+=min(.035,dist(shift(a),shift(b)))*f
        max_pulp_error=max(max_pulp_error,abs(pulp*exp(-work/.016)-mb["screen_pulp_g"]),
            abs(pulp-sum(mb[n] for n in ("screen_pulp_g","waste_g","escaped_pulp_g"))))
        physical &= (mb["waste_g"]<=ma["waste_g"]+1.e-7 or
                     (f>.01 and dist(xyz(b,screen)[:2],xyz(b,"WastePot")[:2])<=.05))
        delivered=wb["captured_ml"]-wa["captured_ml"]
        emptied=drained(b,jug,wa["jug_ml"]+delivered,.090,.088,245.,hz)
        balance=max(balance,abs(wa["jug_ml"]+delivered-emptied-wb["jug_ml"]),
              abs(wb["supplied_ml"]-sum(wb[n+"_ml"] for n in
              ("drained","basin","airborne","jug","spilled"))),
              abs(wb["captured_ml"]-wb["jug_ml"]-wb["returned_ml"]),
              abs(wb["jug_ml"]-mb["residual_ml"]))
        flow_error=max(flow_error,abs((wb["filtered_ml"]-wa["filtered_ml"])*hz-mb["test_out_ml_s"]),
            abs((wb["filtered_ml"]-wa["filtered_ml"]+wb["bypass_ml"]-wa["bypass_ml"])*hz-
                mb["test_in_ml_s"]))
        physical &= (all(wb[f]>=wa[f]-.001 for f in
                        ("returned_ml","captured_ml","drained_ml","filtered_ml","bypass_ml","supplied_ml"))
                     and (wb["returned_ml"]<=wa["returned_ml"]+.001 or inclination(b,jug)>1.))
    film=max(abs(soil*exp(-r["water_ledger"]["captured_ml"]/46.)-
                 r["metrics"]["jug_residue_g"]) for r in rows)
    return {
        "strainer_brush":test(0<off<scrub<reseat<len(rows) and work>0 and physical,
            work_J=work,removed_at_s=elapsed(rows,off),scrub_s=elapsed(rows,scrub),
            reseated_s=elapsed(rows,reseat)),
        "pulp_balance":test(max_pulp_error<.0001 and pulp>=.5 and
            all(r["metrics"]["screen_pulp_g"]<=.02 and r["metrics"]["waste_g"]>=.4
                for r in tail),max_error_g=max_pulp_error,remaining_g=rows[-1]["metrics"]["screen_pulp_g"]),
        "jug_film":test(film<.001 and wash["captured_ml"]>=120 and wash["returned_ml"]>=120
            and soil>=.2 and rows[-1]["metrics"]["jug_residue_g"]<=.02,film_error_g=film,
            rinse_ml=wash["captured_ml"],drained_ml=wash["returned_ml"]),
        "filter_flux":test(test_s>=1.-1e-6 and balance<.01 and flow_error<.01
            and wash["spilled_ml"]<=.1 and wash["jug_ml"]<=2.,duration_s=test_s,
            max_ledger_error_ml=balance,max_flow_error_ml_s=flow_error,
            filtered_ml=wash["filtered_ml"],bypass_ml=wash["bypass_ml"]),
        "slots":test(peak_travel(rows,resident)<.004 and
            all(supported(tail,n,hz=hz) for n in (jug,funnel,resident)) and
            supported(tail,screen,funnel,hz) and all(seating(r)<=.001 and
            all(dist(xyz(r,n),xyz(rows[0],n))<.005 for n in (funnel,jug)) for r in tail))
    },["Pulp loss and film removal use contact work and rinse-volume coefficients."]


def low_lip(r,name,radius,height):
    """Downhill edge of a circular mouth, transformed from the vessel frame."""
    a,b,_=r["rot"][name][2]
    length=hypot(a,b)
    if length<1.e-6:return None
    return point(r,name,(-a*radius/length,-b*radius/length,height))


def measures(key,rows,hz,tail):
    steam=key=="02P"
    pots=("Steamer0","Steamer1") if steam else ("Braiser","Saute")
    names=("GlassJug",) if steam else ("GlassJug","Graduate")
    volumes=("jug_ml",) if steam else ("jug_ml","cup_ml")
    dims=((.058,.112),) if steam else ((.042,.092),(.037,.097))
    radii=(.087,.108) if steam else (.135,.135)
    fmt="water_" if steam else "pot_"
    marks=[fmt+i+"_ml" for i in "ab"]
    first_m=rows[0]["metrics"]
    total=sum(first_m[n] for n in marks+list(volumes))
    errors=0.
    misplaced=0
    totals=[0.,0.]
    started=[None,None]
    tipped=[0.,0.]
    head_error=0.
    moved=[False]*len(names)
    for a,b in zip(rows,rows[1:]):
        before,m=a["metrics"],b["metrics"]
        delta=[m[n]-before[n] for n in marks]
        loss=[before[n]-m[n] for n in volumes]
        received=m["source_ml"]-before["source_ml"]
        spill=m["spill_ml"]-before["spill_ml"]
        errors=max(errors,abs(total+m["source_ml"]-m["spill_ml"]-
            sum(m[n] for n in marks+list(volumes))),abs(sum(delta)-m["pour_ml_s"]/hz),
            abs(sum(loss)+received-spill-sum(delta)))
        if min(*delta,received,spill,*[m[n] for n in marks+list(volumes)])<-.001:
            misplaced+=1
        for i,n in enumerate(names):
            moved[i] |= m[volumes[i]]>=40 and dist(xyz(b,n),xyz(rows[0],n))>=.2
            incoming=received if not steam and loss[i]<-.001 else 0.
            radius,height=dims[i]
            available=before[volumes[i]]+incoming
            expected=drained(b,n,available,2*radius,height,295.,hz)
            head_error=max(head_error,abs(available-expected-m[volumes[i]]))
            if loss[i]<-.001 and (steam or received<(-loss[i]-.001) or inclination(b,n)>30.):
                misplaced+=1
        for j,gain in enumerate(delta):
            if gain<=.001:continue
            i=0 if steam else j
            n=names[i]
            pot=pots[j]
            lip=low_lip(b,n,*dims[i])
            if (gain>loss[i]+.001 or not gripped(b,n) or lip is None or
                lip[2]<=xyz(b,pot)[2] or dist(lip[:2],xyz(b,pot)[:2])>=radii[j]
                or inclination(b,n)<=.1 or not moved[i] or delta[1-j]>.001):
                misplaced+=1
            if started[j] is None:started[j]=b["time_s"]
            totals[j]+=gain
            tipped[j]=max(tipped[j],inclination(b,n))
    fill=[rows[-1]["metrics"][mark] for mark in marks]
    correct=all(abs(x-target)<=10 and abs(x-first_m[mark]-totals[i])<.01
                for i,(x,target,mark) in enumerate(zip(fill,(300.,425.),marks)))
    result={
      "outflow_head":test(head_error<=.001,peak_error_ml=head_error),
      "volume_ledger":test(errors<=.01 and all(
          abs(r["metrics"]["transfer_"+s+"_ml"]-(r["metrics"][marks[j]]-first_m[marks[j]]))<=.01
          for r in rows for j,s in enumerate("ab")),peak_error_ml=errors),
      "directed_pours":test(not misplaced and min(tipped)>1. and min(totals)>100,
          misdirected_frames=misplaced,first_flow_s=started,peak_degrees=tipped,transferred_ml=totals),
      "individual_marks":test(correct,final_ml=fill),
      "measure_return":test(all(supported(tail,n,hz=hz) and all(
          dist(xyz(r,n),xyz(rows[0],n))<=(.005 if steam else .008) and
          r["metrics"][v]<=(3. if steam else 2.) for r in tail) for n,v in zip(names,volumes)))
    }
    if steam:
        for j,n in enumerate(pots):
            insert,lid="SteamInsert"+str(j),"Lid"+str(j)
            t0=first(rows,lambda r:contact(r,n,insert))
            t1=first(rows,lambda r:contact(r,n,lid))
            def residual(r):
                gap=local(r,insert,n)[2]+.028-r["metrics"][marks[j]]*1.e-6/(pi*radii[j]**2)
                return 1000.*gap
            gap=min(residual(r) for r in tail)
            result["stack_"+str(j)]=test(0<t0<t1<len(rows) and gap>=8
               and started[j] is not None and started[j]<rows[t0]["time_s"]
               and supported(tail,insert,n,hz) and supported(tail,lid,n,hz)
               and all(dist(local(r,insert,n)[:2],(0.,0.))<=.002 and
                   abs(local(r,insert,n)[2]-.008)<=.002 and
                   dist(local(r,lid,n)[:2],(0.,0.))<=.002 and
                   abs(local(r,lid,n)[2]-(.129 if j==0 else .123))<=.002 and
                   inclination(r,lid)<=3 for r in tail),insert_s=elapsed(rows,t0),
                   lid_s=elapsed(rows,t1),min_freeboard_mm=gap)
    else:
        travel=0.
        bad=0
        for a,b in zip(rows,rows[1:]):
            loss=a["metrics"]["route_water_ml"]-b["metrics"]["route_water_ml"]
            if loss>1.e-7:
                travel+=dist(xyz(a,"DryPad"),xyz(b,"DryPad"))
                bad+=int(not contact(b,"DryPad") or xyz(b,"DryPad")[2]>.926)
        result["wipe_route"]=test(not bad and travel>.015 and
            rows[-1]["metrics"]["route_water_ml"]<min(1.,first_m["route_water_ml"]),
            contact_path_mm=1000.*travel,unsupported_frames=bad)
        result["island_film"]=film(rows,hz,False)
        result["captured_water"]=test(first_m["source_ml"]==0 and
            rows[-1]["metrics"]["source_ml"]>=sum(totals)-.01 and
            all(max(r["metrics"]["tap_a_ml_s"],r["metrics"]["tap_b_ml_s"])<.001 for r in tail))
    return result,["Quasistatic vessel capacity, lip placement and instantaneous capture require fluid calibration."]


def boards(rows,hz,tail):
    result={}
    brush,clean,dishes="AmberBrush","TealBrush","Tableware"
    boards=("HerbBoard","MeatBoard")
    sheltered=first(rows,lambda r:contact(r,dishes,"CleanRack"))
    result["protect_dishes"]=test(sheltered<len(rows) and supported(tail,dishes,"CleanRack",hz)
         and not any(contact(r,brush,dishes) for r in rows)
         and all(not contact(r,clean,n) for r in rows for n in boards))
    for n in boards:
        start=rows[0]["boards"][n]
        max_err=0.
        work=0.
        bad=0
        used=0.
        wipe=first(rows,lambda r:contact(r,brush,n))
        for a,b in zip(rows,rows[1:]):
            def pos(r):return [x-y for x,y in zip(xyz(r,brush)[:2],xyz(r,n)[:2])]
            work+=.29*hz*impulse(b,brush,n)*min(.025,dist(pos(a),pos(b)))
            item=b["boards"][n]
            oil=start["oil_g"]*exp(-work/.017)
            max_err=max(max_err,abs(item["scrub_J"]-work),abs(item["oil_g"]-oil))
            q=item["rinse_ml"]-a["boards"][n]["rinse_ml"]
            if q<-.001 or (oil>.03 and xyz(b,n)[0]<-.35):
                bad+=1
            if q>.001:
                used+=q
                if (oil>.03 or abs(q-b["metrics"]["clean_flow_ml_s"]/hz)>.001
                    or xyz(b,n)[0]>=-.35 or inclination(b,n)>31):
                    bad+=1
        result[n+"_scrub"]=test(sheltered<wipe<len(rows) and start["oil_g"]>=.5
             and work>=.02 and max_err<=.001 and rows[-1]["boards"][n]["oil_g"]<=.03,
             scrub_s=elapsed(rows,wipe),work_J=work,peak_ledger_error=max_err)
        result[n+"_rinse"]=test(not bad and used>=100 and supported(tail,n,"DrainFeet",hz)
             and all(inclination(r,n)>=65 for r in tail),water_ml=used,invalid_samples=bad)
    result["separation"]=test(all(dist(xyz(r,boards[0]),xyz(r,boards[1]))>=.029 and
        not contact(r,*boards) for r in tail))
    return result,["Oil and groove residue are inferred from sliding work. Splash response is uncalibrated."]


def stages_for(key,rows,hz,tail):
    if key in ("02P","08M"):
        return measures(key,rows,hz,tail)
    return {"01M":rescue,"02M":filterset,"08E":boards}[key](rows,hz,tail)
