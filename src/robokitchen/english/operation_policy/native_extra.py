"""Independent read-only checks for the two hobs and low-counter packing."""
import math
from statistics import mean
from .native import angle, hit, loads, measured, proxy, missing
from .scoring import require,number


def longest(rows,condition):
    start=None
    best=0.
    for r in rows:
        if condition(r):
            start=r["time_s"] if start is None else start
            best=max(best,r["time_s"]-start)
        else:
            start=None
    return best


# Reviewed appliance constants. Units are kg, W, J/(kg K), W/(m K), g.
VESSELS={"Saute":(.935,2460.,458.,19.,120.),"Casserole":(1.123,2250.,403.,206.,175.),
         "Crepe":(.887,2100.,489.,21.,125.),"Saucier":(1.160,1780.,489.,21.,145.)}
GAS={"Saute":((.085,-1.392,.998),("Proxy332","Proxy335","Proxy336")),
     "Casserole":((.640,-1.394,.998),("Proxy362","Proxy365","Proxy366"))}


def pan_energy(rows,hz,n,dial,location,induction):
    """Check power from the control plus contact, and both thermal nodes."""
    dry,rating,capacity,conductivity,water=VESSELS[n]
    observed=next(p["mass_g"] for p in rows[0]["pieces"] if p["id"]==n)
    initial_error=abs(observed-water-dry*1000.)
    source_error=base_error=handle_error=liquid_error=0.
    wrong_contacts=0
    for a,b in zip(rows,rows[1:]):
        level=b["fraction"][dial]
        u,v=a["hob"][n],b["hob"][n]
        tb,th=a["temperature_C"][n],u["handle_C"]
        support,places=(location,("BlackGlassContact",)) if induction else GAS[n]
        seated=(math.dist(b["xyz_m"][n],support)<.015 and
                any(hit(b,n,plate)>1e-6 for plate in places) and angle(b,n)<8.)
        power=rating*level if level>.025 and (not induction or seated) else 0.
        if v["received_W"]>.01 and not seated:wrong_contacts+=1
        source_error=max(source_error,abs(power-v["source_W"]),
                         abs(power*(.84 if induction else .48)*seated-v["received_W"]))
        change=(tb-th)*(.08+.003*conductivity)/hz
        handle_error=max(handle_error,abs(.12*capacity*dry*(v["handle_C"]-th)
                                      -change+.45*(th-22.)/hz))
        base_error=max(base_error,abs((.88*capacity*dry+4.18*water)*(b["temperature_C"][n]-tb)
                        +change+(2.5*(tb-22.)-v["received_W"])/hz))
        liquid_error=max(liquid_error,abs(v["water_g"]-water),abs(v["steam_g"]),abs(v["spill_g"]))
    return measured(max(initial_error,liquid_error)<.01 and source_error<.001 and
                    max(handle_error,base_error)<.0005 and not wrong_contacts,
            loaded_mass_error_g=initial_error,liquid_error_g=liquid_error,power_error_W=source_error,
            handle_error_J=handle_error,base_error_J=base_error,unseated_frames=wrong_contacts)


def hobs(key,rows,hz,tail):
    out={}
    ind=key=="07M"
    if ind:
        bodies=["Crepe","Saucier"]
        dials=["FieldNear","FieldFar"]
        targets={"Crepe":[-.589,.295,.937],"Saucier":[-.131,.295,.937],"AlloyPan":[-1.278,.411,.947]}
        supports=["BlackGlassContact"]*2+["TwinDrainer"]
    else:
        bodies=["Saute","Casserole"]
        dials=["Jet0","Jet1"]
        targets={"Saute":[-.420,-1.337,.946],"Casserole":[1.01,-1.337,.946]}
        supports=["Jade52","Rust80"]

    def cold(r):
        return all(r["fraction"][d]<=.01 and r["hob"][n]["source_W"]==0
                   for d,n in zip(dials,bodies))

    def error(r,n):
        return math.dist(r["xyz_m"][n],targets[n])
    out["off"]=measured(all(cold(r) for r in tail))
    count=sum(1 for r in rows if loads(r) and not cold(r))
    out["no_live_handling"]=measured(count==0,energised_load_frames=count)
    for n,s in zip(targets,supports):
        drift=max(error(r,n) for r in tail)
        contacts=sum(hit(r,n,s)>0 for r in tail)
        out[n+"_location"]=measured(drift<=(.015 if ind else .020) and
             contacts>=.8*len(tail) and max(angle(r,n) for r in tail)<8,
             max_error_mm=1000*drift,contact_samples=contacts,receiver=s)
    for n in bodies:
        out[n+"_energy"]=pan_energy(rows,hz,n,dials[bodies.index(n)],targets[n],ind)
        series=[r["hob"][n] for r in rows]
        e=max(abs(b["received_J"]-a["received_J"]-b["received_W"]/hz)
              for a,b in zip(series,series[1:]))
        gain=series[-1]["received_J"]-series[0]["received_J"]
        consistency=max(abs(p["received_W"]-p["source_W"]*(.84 if ind else .48)
                            *(p["coupled"]==n)) for p in series)
        out[n+"_power"]=measured(e<=.01 and consistency<=.01 and gain>=20,
                                 transfer_J=gain,peak_ledger_error_J=e,
                                 peak_coupling_error_W=consistency)
        start=series[0]["water_g"]
        balance=max(abs(p["water_g"]+p["steam_g"]+p["spill_g"]-start) for p in series)
        out[n+"_water"]=measured(start>=50 and balance<=.2 and
                                  min(p["water_g"] for p in series)>=45,initial_g=start,
                                  balance_error_g=balance)
        out[n+"_readout"]=measured(all(abs(r["temperature_C"][n]-r["hob"][n]["display_C"])<=.501
                                        for r in rows))
    if ind:
        first=next((i for i,r in enumerate(rows) if loads(r)),len(rows))
        initial=rows[0]["xyz_m"]
        out["initial_faults"]=measured(math.dist(initial["AlloyPan"],targets["Crepe"])<=.015
             and error(rows[0],"Saucier")>=.03 and error(rows[0],"Crepe")>=.1)
        test=longest(rows[:first],lambda r: all(.03<=r["fraction"][d]<=.35 for d in dials)
                     and all(r["hob"][n]["received_W"]<=5 for n in bodies)
                     and all(hit(r,n,"BlackGlassContact")>0 for n in ("AlloyPan","Saucier")))
        out["test"]=measured(test>=.09999,low_power_s=test)
        out["isolate"]=measured(first>=3 and first<len(rows) and all(cold(r) for r in rows[first-3:first]))
        simultaneous=longest(rows[first:],lambda r: all(r["hob"][n]["received_W"]>=20
                               and error(r,n)<=.015 for n in bodies))
        out["simultaneous_transfer"]=measured(simultaneous>=.99999,duration_s=simultaneous)
        for n,other in zip(bodies,reversed(bodies)):
            exclusive=longest(rows[first:],lambda r:r["hob"][n]["received_W"]>=20 and
                                               r["hob"][other]["received_W"]<=1)
            out[n+"_exclusive"]=measured(exclusive>=.09999,duration_s=exclusive)
        fault_pair=longest(rows[:first],lambda r:
            all(.03<=r["fraction"][d]<=.35 for d in dials)
            and all(r["hob"][n]["received_W"]<=5. for n in bodies)
            and math.dist(r["xyz_m"]["AlloyPan"],targets["Crepe"])<=.015
            and error(r,"Saucier")>=.03 and abs(r["incompatible_water_g"]-125.)<.01
            and all(hit(r,n,"BlackGlassContact")>.001 for n in ("AlloyPan","Saucier")))
        out["diagnostic_response"]=measured(fault_pair>=.1-1e-6 and
               any(hit(r,"AlloyPan","TwinDrainer")>0. for r in tail),
               no_transfer_with_offset_and_incompatible_s=fault_pair)
        return out,["Visible indicator interpretation and alloy material require review."]

    a,b=bodies
    out["residual"]=measured(10<=rows[0]["temperature_C"][b]<=40 and
                             25<=rows[0]["temperature_C"][a]<=75 and
                             rows[0]["temperature_C"][a]>rows[0]["temperature_C"][b])
    duration=longest(rows,lambda r: not loads(r) and cold(r) and all(
        abs(r["temperature_C"][n]-target)<=3 and error(r,n)<=.02 and hit(r,n,s)>0
        for n,target,s in zip(bodies,(52,80),supports)))
    out["dual_hold"]=measured(duration>=4.9999 and len(tail)>=5*hz+1 and
        all(abs(r["temperature_C"][n]-t)<=3 for n,t in zip(bodies,(52,80)) for r in tail),
        simultaneous_s=duration,final_C={n:rows[-1]["temperature_C"][n] for n in bodies})
    gap=max(abs(r["xyz_m"][n][2]-targets[n][2])*1000. for r in tail for n in bodies)
    out["trivet_gaps"]=measured(gap<=2,max_gap_mm=gap)
    return out,["independent liquid temperature calibration"]


def box_local(r,obj,box):
    x=r["xyz_m"]
    R=r["rot"][box]
    d=[a-b for a,b in zip(x[obj],x[box])]
    return [sum(R[j][k]*d[j] for j in range(3)) for k in range(3)]


def parcels(rows,hz,tail):
    out={}
    masses=rows[0]["fresh_kg"]
    foods={n:v*1000 for n,v in masses.items() if n.startswith(("Floret","Rice"))}
    require(foods and all(number(x) and x>0 for x in foods.values()),"packing:inventory")
    out["inventory"]=measured(all(r["fresh_kg"]==masses for r in rows)
                                  and sum(n.startswith("Floret") for n in foods)>=12)
    tared=next((idx for idx,r in enumerate(rows) if r.get("tare_g") is not None),None)
    require(tared is not None,"packing:missing_tare")
    assignments=set()
    for i,target in enumerate((120,150,180)):
        box,lid,pad,bay=[prefix+str(i+1) for prefix in ("Parcel","Ticket","Cell","Bay")]
        def gross(r):
            return hit(r,box,pad)*hz*1000/9.81
        def seated(r):
            x,y,z=box_local(r,lid,box)
            return (abs(x)<.006 and abs(y)<.006 and abs(z-.051)<.0035 and
                    hit(r,lid,box)>0 and angle(r,lid)<=8)
        def contains(r,n):
            x,y,z=box_local(r,n,box)
            return max(abs(x),abs(y))<.066 and .008<z<.043 and hit(r,n,box)>0
        before=rows[max(0,tared-round(.35*hz)):tared]
        tare=mean(gross(r) for r in before) if before else 0.
        out[box+"_tare"]=measured(len(before)>=round(.35*hz) and
            abs(tare-masses[box]*1000)<=3 and abs(rows[tared]["tare_g"][i]-tare)<=2 and
            all(not any(contains(r,n) for n in foods) for r in before),
            contact_g=tare,displayed_g=rows[tared]["tare_g"][i])
        occupants={n for n in foods if all(contains(r,n) for r in tail)}
        net=sum(foods[n] for n in occupants)
        florets=sum(n.startswith("Floret") for n in occupants)
        rice=sum(foods[n] for n in occupants if n.startswith("Rice"))
        out[box+"_inventory"]=measured(not assignments.intersection(occupants) and
            abs(net-target)<=5 and florets>=4 and rice>0,net_g=net,florets=florets,rice_g=rice)
        assignments.update(occupants)
        lift=next((j for j,r in enumerate(rows)
                   if r["xyz_m"][box][2]-rows[0]["xyz_m"][box][2]>.10),len(rows))
        seal=next((j for j in range(tared,lift) if seated(rows[j])),lift)
        readings=[]
        longest=[]
        for r in rows[tared:seal]:
            if (not loads(r) and hit(r,pad,box)>0 and hit(r,lid,box)==0 and
                    all(contains(r,n) for n in occupants)):
                readings.append(r)
                if len(readings)>=len(longest):
                    longest=readings[:]
            else:
                readings=[]
        stable=longest[-round(.35*hz):]
        weight=mean(gross(r) for r in stable)-tare if stable else None
        out[box+"_net"]=measured(bool(stable) and len(stable)>=round(.35*hz) and
             abs(weight-target)<=5 and abs(stable[-1]["lcd_g"][i]-weight)<=2.5,
             measured_g=weight,stable_frames=len(stable))
        out[box+"_seal"]=proxy(tared<seal<lift<len(rows) and all(seated(r) for r in tail),
             "Gravity seating and preattached numbered lids. No independent seal test or labelling event.")
        travel=rows[lift:]
        out[box+"_free_load"]=measured(bool(travel) and all(
             f["body"] not in occupants|{lid} for r in travel for f in loads(r)))
        crossing=[r for r in travel if abs(r["xyz_m"][box][0]-r["xyz_m"]["ServicePost"][0])<=.09]
        out[box+"_route"]=measured(bool(crossing) and all(
            abs(r["xyz_m"][box][1]-r["xyz_m"]["ServicePost"][1])>=.13 for r in crossing)
            and all(hit(r,box,"ServicePost")==0 for r in travel))
        distance=max(math.dist(r["xyz_m"][box][:2],r["xyz_m"][bay][:2]) for r in tail)
        out[box+"_delivery"]=measured(distance<=.010 and all(
            hit(r,box,bay)>0 and angle(r,box)<=8 for r in tail),max_offset_mm=1000*distance)
    out["all_food"]=measured(assignments==set(foods),placed=len(assignments),stock=len(foods))
    return out,["lid perimeter gap under load","ticket placement event","piece dimensions and zone volumes"]


def stages_for(key,rows,hz,tail):
    if key=="09P":
        return parcels(rows,hz,tail)
    return hobs(key,rows,hz,tail)
