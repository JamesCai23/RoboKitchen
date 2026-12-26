"""Raw contact, weighing, containment, water and soil tests for fresh stock."""
from math import dist, exp, hypot
from .cut_checks import CUT_TASKS, cuts, direct_mass, replay_cuts, tared
from .native_rinse import spray, spin
from .observers import (applied, contact, elapsed, first, gripped, impulse, inclination,
                        local, longest, peak_travel, point, rotation_travel, supported, test, xyz)
from .scoring import require


def groups(key, assigned):
    """Order counts are derived from the original traced physical IDs."""
    wanted={
      "01P":{"Round":(12,0),"Baton":(0,8)},
      "02E":{"Round":(12,0),"Baton":(0,16)},
      "03E":{"Slice":(6,6)},"04E":{"Slice0":(4,4),"Slice1":(4,4)},
      "04P":{"Sample0":(1,0),"Sample1":(0,1)},"05P":{"Slice0":(4,4),"Slice1":(4,4)},
      "06P":{"Floret":(12,6),"Round":(6,12)},"07P":{"Spear":(4,4),"Baton":(8,8)},
      "08P":{"Round":(8,8),"Half":(12,12)},"10P":{"Round":(8,8),"Slice":(6,6)}
    }
    if key=="05E":
        counts=[sum(n.startswith("Round") and v==i for n,v in assigned.items()) for i in range(2)]
        return test(sum(counts)==16 and min(counts)>0,counts={"Round":counts})
    observed={prefix:tuple(sum(n.startswith(prefix) and v==i for n,v in assigned.items())
                           for i in range(2)) for prefix in wanted[key]}
    return test(observed==wanted[key],counts=observed,expected=wanted[key])


def seal(tail, lid, box, rim, hz, food):
    offsets=[local(r,lid,box) for r in tail]
    gap=max(abs(z-rim) for x,y,z in offsets)
    shift=max(max(abs(x),abs(y)) for x,y,z in offsets)
    angle=max(rotation_travel(r["rot"][lid],r["rot"][box]) for r in tail)
    trapped={n for n in food if any(contact(r,n,lid) for r in tail)}
    seated=supported(tail,lid,box,hz)
    return test(seated and not trapped and gap<=.001 and shift<.0035 and angle<=2.,
                direct=seated,vertical_error_mm=gap*1000,slip_mm=shift*1000,angle_deg=angle,
                trapped=sorted(trapped))


def samples(rows, hz, tail, stock):
    """Verify each lot separately. A seal requires the right physical cap."""
    cells=[0.]*15
    contacted=set()
    peak=error=0.
    misplaced=set()
    packs=("ChickenPackA","ChickenPackB")
    for r in rows:
        m=r["metrics"]
        force=sum(impulse(r,n,"Board") for n in packs)*hz
        wipe=impulse(r,"MatCloth","Board")*hz
        peak=max(peak,wipe)
        if force>.5:cells=[.011]*15
        if wipe>.05:
            x,y,z=local(r,"MatCloth","PrepStation")
            for i in range(len(cells)):
                if abs(y+.027)<.04 and abs(x-(i-7)*.18/7)<.036:
                    cells[i]*=exp(-min(1.,wipe*.48))
                    if gripped(r,"MatCloth") and force<=.5:contacted.add(i)
        error=max(error,abs(sum(cells)-m["soil_g"]),abs(force-m["mat_load_N"]),abs(wipe-m["wipe_N"]))
        for i in range(2):
            for name in ("Sample"+str(i),"Remainder"+str(i),"PortionKnife"+str(i)):
                for other in (packs[1-i],"Order"+str(1-i),"Sample"+str(1-i),"Remainder"+str(1-i)):
                    if contact(r,name,other):misplaced.add(name+"/"+other)
    out={
        "wipe_mat":test(peak>.05 and len(contacted)==15 and sum(cells)<=.02 and error<1e-5,
            peak_N=peak,covered_cells=len(contacted),soil_g=sum(cells),peak_error=error),
        "isolate_lots":test(not misplaced,cross_contact=sorted(misplaced))
    }
    for i,n in enumerate(packs):
        cap="SourceCap"+"AB"[i]
        rem="Remainder"+str(i)
        sample="Sample"+str(i)
        out["source_cap_"+str(i)]=seal(tail,cap,n,.044,hz,())
        shelf=(1.921,(-2.590,-2.867)[i],1.366)
        d=max(dist(xyz(r,n),shelf) for r in tail)
        mass=rows[0]["mass_g"]
        source=mass[rem]+mass[sample]
        proper=(d<=.015 and peak_travel(rows,n)>.5 and supported(tail,rem,n,hz)
                and all(any(contact(r,n,u) for u in ("ColdWall","Panel_1155")) for r in tail)
                and any(dist(xyz(r,cap),xyz(r,n))>.1 and contact(r,n,"Board") for r in rows))
        out["return_pack_"+str(i)]=test(proper and source>=120. and mass[rem]>=25.
            and abs(mass[sample]-80.)<=5. and any(contact(r,rem,n) and contact(r,sample,n)
                 for r in rows[:hz//2+1]),
            shelf_error_mm=d*1000,initial_g=source,sample_g=mass[sample],remainder_g=mass[rem])
    return out


def cold(key, rows, hz, tail, stock):
    actors=rows[0]["rot"]
    # Cold rooms 04 and 10 use distinct native hinge names.
    door="ColdDoor" if key=="04P" else "FreshDoor"
    require(door in actors,"chill:missing_door")
    angle=[rotation_travel(actors[door],r["rot"][door]) for r in rows]
    first_open=next((k for k,v in enumerate(angle) if v>65.),len(rows))
    closed=next((k for k in range(first_open,len(rows)) if angle[k]<=2.),len(rows))
    second=next((k for k in range(closed,len(rows)) if angle[k]>65.),len(rows))
    first_work=first(rows,lambda r:any(contact(r,n,"PreBasket" if key=="10P" else "PortionKnife0")
                                       for n in stock))
    heat=dict.fromkeys(stock,4.)
    error=0.
    for r in rows:
        for n in stock:
            inside=xyz(r,n)[0]>(2.8 if key=="10P" else 1.68)
            env=r["metrics"]["fridge_C"] if inside else 22.
            heat[n]+=(env-heat[n])*(1.-exp(-1/hz/345.))
            error=max(error,abs(heat[n]-r["temperature_C"][n]))
    out={"refrigerate":test(first_open<closed<first_work<second<len(rows)
              and max(angle[-len(tail):])<=2. and
              all(xyz(rows[closed],n)[0]<(2.8 if key=="10P" else 1.68) for n in stock),
              first_open_s=elapsed(rows,first_open),closed_s=elapsed(rows,closed),
              first_work_s=elapsed(rows,first_work),second_open_s=elapsed(rows,second),
              final_deg=max(angle[-len(tail):])),
         "food_temperature":test(error<.001,peak_error_C=error,final_C=heat)}
    if key=="10P":
        for i,z in enumerate((1.086,1.367)):
            dish="Order"+str(i)
            delta=max(dist(xyz(r,dish),(3.081,-3.055,z)) for r in tail)
            moved=any(gripped(r,dish) for r in rows[second:])
            supported_by_shelf=all(any(dish in pair.split("/") and
                    all(not p.startswith(("Order","Cover","Slice","Round","Platform")) for p
                        in pair.split("/") if p!=dish) and v>1e-6 for pair,v in r["contacts_Ns"].items())
                        for r in tail)
            out["shelf_"+str(i)]=test(delta<=.015 and moved and supported_by_shelf,
                offset_mm=delta*1000.,moved=moved,supported=supported_by_shelf)
        out["free_payload"]=test(all(all(p["body"] in ("Order0","Order1") for p in applied(r))
                                     for r in rows[second:]))
    return out


def carry(rows, hz, tail, assigned):
    tray="CarryTray"
    prior="ExistingLoad"
    body=["Order0","Order1"]
    reference=local(rows[0],prior,tray)
    width=(.2145,.127)
    baseline=xyz(rows[0],"PrepStation")[2]
    shift=max(dist(local(r,prior,tray),reference) for r in rows)
    tilt=max(inclination(r,tray) for r in rows)
    weights={n:rows[0]["mass_g"][n] for n in body+list(assigned)}
    weights[prior]=105.
    total=468.+sum(weights.values())
    lifted=[r for r in rows if xyz(r,tray)[2]>baseline+.03]
    passage=[r for r in lifted if xyz(r,tray)[2]>baseline+.23]
    margin=None
    spill=set()
    for r in lifted:
        xy=[0.,0.]
        for n,mass in weights.items():
            p=local(r,n,tray)
            for j in range(2):xy[j]+=p[j]*mass/total
            if n in assigned:
                x,y,z=local(r,n,body[assigned[n]])
                if hypot(x,y)>.0921 or not .003<=z<=.061:spill.add(n)
        clearance=min(w-abs(p) for w,p in zip(width,xy))
        margin=clearance if margin is None else min(margin,clearance)
    steady=longest(rows,lambda r:xyz(r,tray)[2]>baseline+.03 and
                   all(impulse(r,tray,n)>.0005 for n in body))
    crossed=any(xyz(r,tray)[1]<-2.3 for r in passage) and any(xyz(r,tray)[1]>0 for r in passage)
    errors=[max(dist(xyz(r,n),(x,.152,.94)) for r in tail)
            for x,n in zip((1.14,.93),body)]
    return {
        "balance":test(shift<=.005 and tilt<=10 and margin is not None and margin>=.015
            and not spill and steady>=.4-1e-6 and supported(lifted,prior,tray,hz)
            and all(supported(lifted,n,tray,hz) for n in body),
            existing_shift_mm=shift*1000.,tilt_deg=tilt,steady_s=steady,spill=sorted(spill),
            margin_mm=None if margin is None else 1000.*margin),
        "cross_aisle":test(crossed and len(passage)>=3*hz and
            all(all(p["body"]==tray for p in applied(r)) for r in lifted)
            and any(gripped(r,tray) for r in passage),high_frames=len(passage),traversed=crossed),
        "rear_pass":test(max(errors)<=.015 and supported(tail,tray,"RearBay",hz)
            and all(supported(tail,n,tray,hz) for n in body),
            bay_error_mm=[v*1000. for v in errors])
    }


def drying(rows, hz, tail, food):
    """Integrate salt, osmotic loss, collector runoff and contact-pad uptake."""
    one="PrepStation" not in rows[0]["rot"]
    count=1 if one else 2
    stock=[8./count]*count
    pool=[0.]*count
    pads=pool.copy()
    capacity=6. if one else 4.4
    salt=dict.fromkeys(sorted(food),0.)
    exuded=salt.copy()
    wet=salt.copy()
    previous={}
    error=pressure=0.
    drain_time=pad_time=None
    contacted=set()
    clearance=1.
    for k,r in enumerate(rows):
        m=r["metrics"]
        force=0.
        for i in range(count):
            tip="Sprinkle"+str(i)
            source=point(r,tip,(0.,0.,.041 if one else 0.))
            prior=previous.get(tip,source)
            previous[tip]=source
            speed=(dist(source[:2],prior[:2]) if one else abs(source[1]-prior[1]))*hz
            sieve="Sieve"+str(i)
            receiver="DripBowl"+str(i)
            x,y,z=local(r,sieve,receiver)
            gap=z+(.066-.0028 if one else .052-.0034)-.004
            clearance=min(clearance,gap if hypot(x,y)<.01 else -1.)
            for n in salt:
                if not one and i!=1-int(n[5]):continue
                dx,dy,dz=[a-b for a,b in zip(source,xyz(r,n))]
                axis=r["rot"][tip][2][2]
                if one:
                    shaking=(axis<-.925 and speed>.017 and .025<dz<.088 and hypot(dx,dy)<.039)
                else:
                    shaking=(axis>.94 and speed>.019 and .04<dz<.078 and abs(dx)<.116 and abs(dy)<.027)
                on=impulse(r,n,sieve)>1e-5
                if on and shaking:
                    dose=min(stock[i],(.245 if one else .151)/hz)
                    salt[n]+=dose
                    stock[i]-=dose
                if on and salt[n]>.01:
                    amount=min(.73-exuded[n],1.33*salt[n]/hz)
                    exuded[n]+=amount
                    wet[n]+=amount
                    runoff=min(max(0.,wet[n]-.245),.0075 if one else .0065)
                    wet[n]-=runoff
                    pool[i]+=runoff
                load=impulse(r,n,"Sheet"+str(i))*hz
                if on and load>.025:
                    force+=load
                    amount=min(wet[n],min(.64,1.5*load)/hz,capacity-pads[i])
                    wet[n]-=amount
                    pads[i]+=amount
                    if amount>0.:contacted.add(n)
                    if pad_time is None and amount>0.:pad_time=k
                error=max(error,abs(wet[n]-m["surface_g"][n]),abs(salt[n]-m["salt_g"][n]),
                          abs(exuded[n]-m["expelled_g"][n]))
            error=max(error,abs(stock[i]-(m["shaker_g"] if one else m["shaker_g"][i])),
                      abs(pads[i]-m["pad_g"][i]),abs(pool[i]-m["pool_ml"][i]))
        pressure=max(pressure,force)
        if drain_time is None and sum(pool)>=3.:drain_time=k
        error=max(error,abs(force-m["blot_N"]),abs(sum(salt.values())+sum(stock)-8.),
                  abs(sum(wet.values())+sum(pads)+sum(pool)-sum(exuded.values())))
    distance=min(dist(xyz(r,n)[:2],xyz(r,q)[:2]) for r in tail for n in salt for q in salt if n<q)
    return {
        "extraction_ledger":test(error<.001,peak_error=error),
        "season":test(min(salt.values())>=.03 and max(salt.values())<=.6,
                      min_salt_g=min(salt.values()),max_salt_g=max(salt.values()),remaining_g=sum(stock)),
        "collect":test(clearance>=.010 and sum(pool)>=3.,
                       liquid_ml=sum(pool),minimum_clearance_mm=clearance*1000.),
        "blot":test(pressure>=.1 and sum(pads)>=1. and max(pads)<=capacity*.95 and
                    sum(wet.values())<=2. and len(contacted)==16 and
                    drain_time is not None and pad_time is not None and drain_time<pad_time,
                    pressure_N=pressure,uptake_g=sum(pads),contacted=len(contacted),
                    remaining_g=sum(wet.values())),
        "single_layer":test(distance>=.056*.95,min_center_spacing_mm=distance*1000.)
    }


def stages_for(key, rows, hz, tail):
    if key=="03P":return spin(rows,hz,tail)
    require(key in CUT_TASKS and hz==20,"fresh:unsupported")
    out,stock,cut_times=replay_cuts(key,rows,hz)
    assigned,edible,waste=direct_mass(rows,tail,hz,stock)
    a=rows[0]
    newer="PrepStation" not in a["rot"]
    tools=sorted({v["actor"] for v in out["cut_path"]["presses"].values()})
    food={n for n in stock if not n.startswith(("End","BatonEnd","Ribbon","Root","Core","Remainder"))}
    require(set(a["pieces"]).intersection(stock)==food,"fresh:unknown_classification")
    mass=a["mass_g"]
    total=sum(mass[n] for n in stock)
    remainder=sum(mass[n] for n in stock if n.startswith("Remainder"))
    error=abs(sum(edible)+waste["held_g"]+remainder-total)
    out["allocation"]=groups(key,assigned)
    out["material"]=test(not waste["missing"] and not waste["uncollected"] and
        error<.01 and (key!="02E" or 270<=total<=330) and (key!="03E" or 570<=total<=630),
        stock_g=total,edible_g=edible,unaccounted_g=error,retained_g=remainder,**waste)
    gaps=["Pre-scored rigid bonds and supported cutter pressure approximate food fracture."]
    if key in ("01P","03E","04P","10P"):
        out.update(tared(rows,hz,assigned,edible))
    if key in ("01P","07P","08P","10P"):
        out.update(spray(key,rows,hz,tail,stock,tools))
        gaps.append("Spray exposure is assigned to a bonded lot from its basket contacts.")
    if key in ("04P","05P","08P","10P"):
        height=.048 if key=="04P" else .074 if newer else .083
        for i in ("0","1"):
            out["cover_"+i]=seal(tail,"Cover"+i,"Order"+i,height,hz,food)
        gaps.append("Rim support and lid fit are measured, independent clip or leak sensors are unavailable.")
    if key in ("04E","05P","10P"):
        left="Round" if key=="10P" else "Slice0"
        misplaced=sorted(n for n,i in assigned.items() if any(
             local(r,n,"Order"+str(i))[0]*(-1 if n.startswith(left) else 1)<=.002 for r in tail))
        out["dividers"]=test(not misplaced,misplaced=misplaced)
    if key in ("04P","10P"):
        out.update(cold(key,rows,hz,tail,stock))
    if key=="01P":
        gaps.append("Blade depth is relative to an open horizontal rack on the station.")
    elif key=="02E":
        ribbons=sum(mass[n] for n in stock if n.startswith("Ribbon"))
        out["peelings"]=test(ribbons>=3. and all(supported(tail,n,"Trimmings",hz)
                for n in ("Ribbon0","Ribbon1")),peel_g=ribbons)
        gaps.append("One ribbon represents each peel. Verify the peel path and scrap bowl on video.")
    elif key=="03E":
        out["squash"]=test(abs(sum(edible)-540.)<=2. and abs(edible[0]-edible[1])<=.1*min(edible)
                  and abs(mass["Core0"]-60.)<=.1,edible_g=edible,core_g=mass["Core0"])
        gaps.append("Seeds and stem are encoded as a single core body.")
    elif key=="04P":
        out.update(samples(rows,hz,tail,stock))
        gaps.append("Contact soil is estimated on a 15-cell mat. Lot-code legibility requires video.")
    elif key=="04E":
        gaps.append("Ribs and seeds share one rigid core per pepper.")
    elif key=="05P":
        extras=("OtherApple","OtherPear")
        damaged={n for n in extras if any(contact(r,n,t) for t in tools for r in rows)}
        out["spares"]=test(not damaged and all(supported(tail,n,"ProduceDrawer",hz)
            and peak_travel(rows,n)>.015 for n in extras),cut=sorted(damaged))
        gaps.append("Fruit maturity and exposed core texture require visual review.")
    elif key=="05E":
        out.update(drying(rows,hz,tail,food))
        gaps.append("Salt extraction and sheet uptake use a bounded per-round film model.")
    elif key=="06P":out.update(carry(rows,hz,tail,assigned))
    elif key=="07P":
        dims={n:max(a["pieces"][n]["dims_m"]) for n in food}
        deviation=max(abs(dims[s]-dims[b]) for s in dims if s.startswith("Spear")
                      for b in dims if b.startswith("Baton"))
        out["length_match"]=test(deviation<=.010,max_error_mm=deviation*1000.)
        start=max(cut_times["Trimmer"+i][1] for i in "01")
        stop=min(cut_times["Knife"+i][0] for i in "01")
        def aligned(r):
            for i,n in enumerate(("Spear0","Spear4")):
                batons=[xyz(r,"Baton%d_0%d"%(i,k)) for k in range(4)]
                dx,dy=[xyz(r,n)[j]-sum(v[j] for v in batons)/4. for j in (0,1)]
                if (not contact(r,n,"Board") or abs(dx)>.009 or not .038<dy<.072
                        or r["rot"][n][0][0]<.984):
                    return False
            return True
        count=sum(aligned(r) for r in rows[start:stop])
        out["length_guide"]=test(count>=5,aligned_frames=count,trimmed_s=elapsed(rows,start),
                                 first_cut_s=elapsed(rows,stop))
    elif key=="08P":
        dirty={t for t in tools if any(contact(r,t,"PreBasket") for r in rows)}
        out["clean_cutters"]=test(not dirty,dirty=sorted(dirty))
    if key in ("07P","08P"):gaps.append("Sink pools do not independently measure standing water in each order.")
    return out,gaps
