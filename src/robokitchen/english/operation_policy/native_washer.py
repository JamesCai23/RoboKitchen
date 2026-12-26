"""Dishwashing and decanting, replayed from local poses, contact and flow."""
from math import atan2, cos, degrees, dist, exp, hypot, pi, sin, sqrt
from .observers import (contact, first, impulse, inclination, local, peak_travel,
                        point, rotation_travel, supported, test, xyz)
from .native_wet import low_lip


def spin(key,rows,hz,tail):
    arm="SprayArm"
    racks=("SlideBasket0",) if key=="03M" else ("SlideBasket0","SlideBasket1")
    travel=dry_test=illegal=error=0.
    for a,b in zip(rows,rows[1:]):
        def heading(r):
            R=r["rot"][arm]
            return atan2(R[1][0],R[0][0])
        delta=abs(degrees((heading(b)-heading(a)+pi)%(2*pi)-pi))
        m=b["metrics"]
        if delta*hz<400 and m["door_deg"]<=2. and m["rack_extension_mm"]<5:
            travel+=delta
            if m["dial"]<.01:dry_test+=delta
        flow=m["spray_ml_s"]
        error=max(error,abs(delta*hz-m["arm_speed_deg_s"]),
                  abs(flow-min(1.,delta*hz/258.)*48.) if flow>0 else 0.)
        if flow>0 and (m["door_deg"]>2 or m["rack_extension_mm"]>=5 or
                       (key=="03M" and m["latch_depth_mm"]<2.)):
            illegal+=flow/hz
    ok=all(r["metrics"]["spray_ml_s"]>=30 and
           r["metrics"]["door_deg"]<=2. and r["metrics"]["supply_ml_s"]<=.001
           for r in tail)
    return {
        "rack_travel":test(all(peak_travel(rows,n)>.15 and
            all(dist(xyz(r,n),xyz(rows[0],n))<.005 for r in tail) for n in racks)),
        "rotor_cycle":test(travel>=330 and (key!="03M" or dry_test>=330) and ok and error<.01,
            total_deg=travel,dry_test_deg=dry_test,peak_rate_error=error),
        "interlock":test(illegal<=1.,unsafe_ml=illegal)
    }


def tongue_mm(r):
    pt=point(r,"WashDoor",(-.015,0.,.700))
    if abs(.511-pt[1])>.0025 or abs(.852-pt[2])>.0025:
        return 0.
    return max(0.,1000.*(-1.364-pt[0]))


def jets(r,n):
    """Independent area quadrature over each inverted bowl mouth."""
    rad,h=(.064,.063) if n=="Chowder" else (.047,.073)
    hits=sampled=0
    for i in range(-17,18):
        for j in range(-17,18):
            if i*i+j*j>17*17:
                continue
            sampled+=1
            x,y,_=point(r,n,(rad*i/17.,rad*j/17.,h))
            dy=y-xyz(r,"SlideBasket0")[1]
            if (abs(dy-round(dy/.019375)*.019375)>.0025 and hypot(x+1.609,y-.511)<.227):
                hits+=1
    return 100.*hits/sampled


def blocked(rows,hz,tail):
    screen,rack,ladle="SumpScreen","SlideBasket0","CrossLadle"
    bowls=("Chowder","Ramen")
    start=rows[0]["metrics"]
    def locked(r):
        return (dist(local(r,screen,rack),(.051,-.083,0.))<=.010 and
                abs(r["rot"][screen][0][1])>.966 and inclination(r,screen)<14.1 and
                contact(r,screen,rack))
    def gap(r):
        x,y,z=point(r,ladle,(0.,0.,-.10))
        return max(z-.254,hypot(x+1.609,y-.511)-.249)
    invalid=0
    rinsed=0.
    soil=start["filter_scraps_g"]
    peak_error=0.
    for a,b in zip(rows,rows[1:]):
        x,y=a["metrics"],b["metrics"]
        waste=y["waste_g"]-x["waste_g"]
        water=y["filter_rinse_ml"]-x["filter_rinse_ml"]
        if waste>.0001:
            p=xyz(b,screen)
            invalid+=int(inclination(b,screen)<130 or dist(p[:2],(-.612,1.213))>.041 or not 1.015<p[2]<1.23)
        if water>.001:
            invalid+=int(inclination(b,screen)>16.3 or dist(xyz(b,screen),(-1.713,1.51,.987))>.033
                         or abs(water-y["supply_ml_s"]/hz)>.001)
            rinsed+=water
        invalid+=int(water<-.001 or waste<-.0001)
        soil=(soil-waste)*exp(-water/31.)
        peak_error=max(peak_error,abs(soil-y["filter_scraps_g"]))
    terminal=min(tongue_mm(r) for r in tail)
    area=min(jets(r,n) for n in bowls for r in (tail[0],tail[-1]))
    return {
        "blocked_reset":test(gap(rows[0])<=0. and contact(rows[1],*bowls) and
            dist(xyz(rows[0],bowls[0])[:2],xyz(rows[0],bowls[1])[:2])<.08 and
            start["filter_scraps_g"]>=1),
        "clean_filter":test(peak_error<.001 and invalid==0 and rinsed>=80 and
            rows[-1]["metrics"]["waste_g"]>=.9 and soil<=.05,
            rinse_ml=rinsed,residue_g=soil,invalid_frames=invalid,peak_error_g=peak_error),
        "locked_filter":test(all(locked(r) for r in tail)),
        "arm_path":test(all(gap(r)>=.005 for r in tail) and supported(tail,ladle,"LadleCradle",hz)),
        "exposed":test(area>=65 and all(all(inclination(r,n)>165 and contact(r,n,rack) for n in bowls)
            and dist(xyz(r,bowls[0])[:2],xyz(r,bowls[1])[:2])>.12 for r in tail),min_area_pct=area),
        "door_catch":test(terminal>=2. and all(tongue_mm(r)>=2. for r in rows
                    if r["metrics"]["spray_ml_s"]>0.),min_insertion_mm=terminal)
    }


def fragile(rows,hz,tail):
    from .liquid_checks import drained as glass_outflow
    out={}
    glasses=("StemA","StemB")
    for n in glasses:
        start=rows[0]["metrics"]["glass_soil_g"][n]
        invalid=0
        err=0.
        water=0.
        for a,b in zip(rows,rows[1:]):
            ma,mb=a["metrics"],b["metrics"]
            q=mb["glass_rinse_ml"][n]-ma["glass_rinse_ml"][n]
            drained=mb["glass_drained_ml"][n]-ma["glass_drained_ml"][n]
            tip=point(b,n,(0.,0.,.104))
            active=(b["rot"][n][2][2]>.95 and dist(tip[:2],(-.452,.444))<.028 and .709<tip[2]<1.014)
            wanted=mb["supply_ml_s"]/hz if active else 0.
            expected_out=glass_outflow(b,n,ma["glass_water_ml"][n]+wanted,.064,.104,320.,hz,True)
            err=max(err,abs(expected_out-drained),abs(q-wanted),abs(drained*hz-mb["glass_exit_ml_s"][n]),
                    abs(mb["glass_rinse_ml"][n]-mb["glass_drained_ml"][n]-mb["glass_water_ml"][n]),
                    abs(start*exp(-mb["glass_rinse_ml"][n]/27.)-mb["glass_soil_g"][n]))
            if (q<-.001 or drained<-.001 or drained>320./hz+.001 or
                sum(v for p,v in b["contacts_Ns"].items() if n in p.split("/"))>.51):
                invalid+=1
            x,y,z=xyz(b,n)
            if x<-.14 and -.352<y<.057 and z<.782:invalid+=1
            water+=q
        out[n+"_rinse"]=test(start>.02 and invalid==0 and err<=.001 and water>=75 and
            rows[-1]["metrics"]["glass_soil_g"][n]<=.02,
            actual_ml=water,invalid_samples=invalid,max_ledger_error=err)
        out[n+"_invert"]=test(supported(tail,n,"RibMat",hz) and
            all(inclination(r,n)>=160 and r["metrics"]["glass_water_ml"][n]<=2 for r in tail))
    rack={"Ramekin"+str(i):"SlideBasket1" for i in range(4)}
    rack.update(SteelA="SlideBasket0",SteelB="SlideBasket0")
    out["sorted_dishes"]=test(all(not contact(rows[1],n,slot) and supported(tail,n,slot,hz)
            for n,slot in rack.items()))
    out["programme"]=test(all(abs(r["metrics"]["dial"]-.84)<=.03 and
          xyz(r,"SlideBasket0")[2]-xyz(r,"SprayArm")[2]>=.021 for r in tail))
    return out


def stockpot(rows,hz,tail):
    pot,blade,bin_="SoupKettle","PlateScraper","Rack0"
    plates=["SidePlate"+s for s in "ABC"]
    start=rows[0]["metrics"]
    bad=0
    error=0.
    soil_error=0.
    strokes={n:0. for n in plates}
    for a,b in zip(rows,rows[1:]):
        ma,mb=a["metrics"],b["metrics"]
        delivered=mb["receiver_ml"]-ma["receiver_ml"]
        discarded=mb["lost_liquid_ml"]-ma["lost_liquid_ml"]
        if delivered>.001:
            lip=low_lip(b,pot,.071,.132)
            bad+=int(lip is None or lip[2]<=.999 or dist(lip[:2],(-.276,.493))>=.107
                     or inclination(b,pot)<30)
        if min(delivered,discarded)<-.001:bad+=1
        error=max(error,abs(delivered+discarded-mb["flow_ml_s"]/hz),
                  abs(start["liquid_ml"]-mb["liquid_ml"]-mb["receiver_ml"]-mb["lost_liquid_ml"]))
        for n in plates:
            p=xyz(b,blade)
            q=xyz(b,n)
            if (impulse(b,n,blade)*hz>.18 and abs(p[0]-q[0])<.028 and abs(p[1]-q[1])<.062
                    and abs(q[0]+.926)<.30 and .12<.369-q[1]<.18):
                strokes[n]+=max(0.,p[1]-xyz(a,blade)[1])
                bad+=int(mb["liquid_ml"]>3.)
            predicted=max(0.,start["soil_g"][n]-42.*strokes[n])
            soil_error=max(soil_error,abs(predicted-mb["soil_g"][n]))
        soil_error=max(soil_error,abs(sum(start["soil_g"].values())-mb["caddy_g"]-sum(mb["soil_g"].values())))
    final=rows[-1]["metrics"]
    def clearance(r):
        y=point(r,pot,(.193,0.,.106))[1]
        return min(y-.013,xyz(r,pot)[1]-.075)-xyz(r,bin_)[1]+.244
    def separation(r):
        radii={pot:.075,"Plate11":.096,**dict.fromkeys(plates,.063)}
        return min(dist(xyz(r,n)[:2],xyz(r,o)[:2])-q-u for n,q in radii.items()
                   for o,u in radii.items() if n<o)
    return {
       "decant":test(start["liquid_ml"]>=100 and error<=.001 and not bad and
            final["receiver_ml"]>=95 and final["lost_liquid_ml"]<=3 and final["liquid_ml"]<=3,
            delivered_ml=final["receiver_ml"],max_error_ml=error,invalid_frames=bad),
       "scrape_each":test(soil_error<=.001 and min(strokes.values())>.015 and
            sum(final["soil_g"].values())<=.2 and final["caddy_g"]>=1,
            sweep_m=strokes,remaining_g=final["soil_g"],max_error_g=soil_error),
       "load_lower":test(all(supported(tail,n,bin_,hz) for n in plates+[pot,"Plate11"])
            and all(inclination(r,"FoldedFork")>=80 and clearance(r)>=.005 and separation(r)>=.004
            and min(xyz(r,n)[2] for n in plates+[pot])>=.202 and r["raw"]["WashDoor"]*88<=2.
            for r in tail),clearance_mm=1000.*min(clearance(r) for r in tail))
    }


def stages_for(key,rows,hz,tail):
    if key=="04M":
        out=stockpot(rows,hz,tail)
        gaps=["Scraped residue and spout capture are geometric transport models."]
    else:
        out=spin(key,rows,hz,tail)
        out.update((blocked if key=="03M" else fragile)(rows,hz,tail))
        gaps=["Spray rate is derived from measured angular speed, not a pressure sensor.",
              "Filter/soil, latch and glass response need calibration."]
    return out,gaps
