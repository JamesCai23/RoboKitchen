"""Trace-only mechanical and calorimetric checks for the EN pilots.

No import of the controller, physics step, verdict generator or release log.
"""
from collections import Counter
from math import dist,hypot,pi
from .scoring import number,require

FOOD={("Carrot" if i%2 else "Potato")+"%02d"%i for i in range(24)}
POT="ChowderPot"
LADLE="SoupLadle"
CLOTH="CounterCloth"
BOWLS={"Serving"+str(i) for i in range(3)}


def check(ok,**fields):
    return dict(status="pass" if ok else "fail",**fields)


def calorimetry(rows):
    initial=rows[0]["heat"]["initial_J"]
    max_error=0.
    max_temp_error=0.
    paths={POT:"ReviewFlow/SoupSurface",LADLE:"ReviewFlow/cup",
           **{n:"Broth_"+n for n in BOWLS}}
    for row in rows:
        h=row["heat"]
        require(all(number(h[name]) for name in ("initial_J","stored_J","ambient_J","spilled_J")),
                "heat:nonfinite")
        e=initial-h["stored_J"]-h["ambient_J"]-h["spilled_J"]
        max_error=max(abs(e),abs(initial-h["initial_J"]),max_error)
        f=row["liquid_ml"]
        for n,ml in {POT:f["pot"],LADLE:f["cup"],**f["bowls"]}.items():
            if ml>.05:
                t=h["liquid_C"][n]
                u=row["temperature_C"][paths[n]]
                require(number(t) and number(u),"heat:nonfinite_readout")
                max_temp_error=max(max_temp_error,abs(t-u))
    finals=rows[-1]["heat"]["liquid_C"]
    values={n:round(finals[n],3) for n in sorted(BOWLS) if n in finals}
    return check(max_error<=.025 and max_temp_error<=.001 and len(values)==3,
                 peak_balance_error_J=max_error,peak_readout_error_C=max_temp_error,
                 final_broth_C=values)


def liquid_forces(rows,hz):
    # Sampled buoyancy is integrated over the *following* physics interval.
    # Recover displaced volumes from the impulses independently of any
    # published visual surface or per-task passed flag.
    last={}
    impulse_error=0.
    displaced_error=0.
    level_error=0.
    cup_peak=0.
    covered=set()
    max_substeps=0
    for i,row in enumerate(rows):
        measured=row["hydrostatics"]
        f=row["liquid_ml"]
        samples=measured["count"]
        force=f["buoyancy_N"]
        fluid=f["immersed"]
        impulse=measured["upward_Ns"]
        require(samples==(round(240/hz) if i else 0),"hydro:substeps")
        require(impulse.keys()==last.keys(),"hydro:sample_ids")
        require(force.keys()==fluid.keys() and set(force)<=FOOD,"hydro:body_ids")
        max_substeps=max(samples,max_substeps)
        for n,v in last.items():
            require(number(impulse[n]) and impulse[n]>=0,"hydro:impulse")
            impulse_error=max(impulse_error,abs(impulse[n]-v/hz))
        displaced=Counter()
        for body,value in force.items():
            vessel=fluid[body]
            require(vessel in ({POT,LADLE}|BOWLS) and number(value) and value>0,"hydro:buoyancy")
            volume=value*1000/9.81
            hull=pi*9**2*16/1000 if body.startswith("Carrot") else 18*18*17/1000
            require(volume<=hull+.0001,"hydro:hull_volume")
            displaced[vessel]+=volume
            if vessel==LADLE:
                covered.add(body)
        displaced_error=max(displaced_error,abs(displaced[LADLE]-f["cup_displacement_ml"]))
        cup_peak=max(cup_peak,displaced[LADLE])
        for n,ml in {POT:f["pot"],**f["bowls"]}.items():
            # Vertical-wall pot or bowl. Base thickness differs by 2 mm.
            radius=.184 if n==POT else .076
            base=row["xyz_m"][n][2]+(.010 if n==POT else .012)
            height=f["level_m"][n]-base
            if ml>1e-8:
                level_error=max(level_error,abs(height*pi*radius**2*1e6-ml-displaced[n]))
            else:
                require(abs(height)<=.0001,"hydro:empty_surface")
        last=force
    return check(impulse_error<=1e-7 and displaced_error<=.02 and
                 level_error<=.10 and cup_peak>5,
                 peak_impulse_error_Ns=impulse_error,peak_displacement_error_ml=displaced_error,
                 peak_surface_error_ml=level_error,peak_displaced_ml=cup_peak,
                 immersed_in_ladle=len(covered),substeps_per_sample=max_substeps)


def counter_motion(rows):
    # Wiping must occur on contact after service. An idle cloth also has
    # resting contact, so counting every contact sample would overstate travel.
    first=rows[0]["metrics"]
    base=first["counter_ml"]+first["cloth_uptake_ml"]-first["spill_ml"]
    peak=0.
    missing=0
    active=[]
    distance=0.
    served=None
    bad_spots=0
    for prior,row in zip(rows,rows[1:]):
        m=row["metrics"]
        if served is None and min(m[k+"_ml"] for k in "abc")>=20:
            served=row["time_s"]
        peak=max(peak,abs(base-m["counter_ml"]-m["cloth_uptake_ml"]+m["spill_ml"]))
        gain=m["cloth_uptake_ml"]-prior["metrics"]["cloth_uptake_ml"]
        hits=row["contacts_Ns"]
        travel=dist(row["xyz_m"][CLOTH][:2],prior["xyz_m"][CLOTH][:2])
        if gain<-.00001:
            missing+=1
        if gain>.00001:
            contact=hits.get(CLOTH+"/Worktop0_shape",hits.get("Worktop0_shape/"+CLOTH,0))
            active.append(row["time_s"])
            distance+=travel
            if not (contact>0 and travel>1e-7 and served is not None):
                missing+=1
        if "counter_spots_ml" in rows[0]:
            prior_spots=prior["counter_spots_ml"]
            current=row["counter_spots_ml"]
            require(len(current)==len(prior_spots)==8,"counter:spot_inventory")
            if any(not (number(q) and -.000001<=q<=p+.000001) for p,q in zip(prior_spots,current)):
                bad_spots+=1
            peak=max(peak,abs(sum(current)+m["spill_ml"]-m["counter_ml"]))
    return check(peak<=.001 and missing==0 and bad_spots==0 and distance>.05,
                 initial_ml=base,max_balance_error_ml=peak,wiping_samples=len(active),
                 wipe_interval_s=[active[0],active[-1]] if active else [],
                 contact_travel_mm=distance*1000,unexplained_changes=missing+bad_spots)


def maize_mechanics(rows,hz,items):
    out={}
    if "grease_g" not in rows[0]:
        return out
    err=0.
    first=rows[0]["grease_g"]
    initial=sum(first.values())
    unexplained=0
    for p,r in zip(rows,rows[1:]):
        a,b=p["grease_g"],r["grease_g"]
        require(a.keys()==b.keys() and all(number(v) and v>=0 for v in b.values()),"oil:inventory")
        err=max(err,abs(sum(b.values())-initial),abs(b["StoneRest"]-r["metrics"]["rest_oil_g"]),
                abs(b["SlottedBlade"]-r["metrics"]["blade_oil_g"]))
        for actor in ("StoneRest","SlottedBlade"):
            if a[actor]-b[actor]>.000001:
                hits=r["contacts_Ns"]
                touched=hits.get(actor+"/LinenPad",hits.get("LinenPad/"+actor,0))
                if touched<=0 or b["LinenPad"]<=a["LinenPad"]:
                    unexplained+=1
    out["oil_ledger"]=check(err<=.0001 and unexplained==0,
        peak_error_g=err,unexplained_losses=unexplained,absorbed_g=rows[-1]["grease_g"]["LinenPad"]-first["LinenPad"])
    if "edge_overlap_m" in rows[0]:
        peaks={}
        for actor,event in items.items():
            t=event["lift_s"]
            prior=[r["edge_overlap_m"][actor] for r in rows if t is not None and r["time_s"]<t]
            peaks[actor]=max(prior,default=0.)*1e3
        out["blade_entry_per_piece"]=check(min(peaks.values())>=10,
                peak_overlap_before_lift_mm=peaks)
    return out


def extra_checks(key,rows,hz,result):
    out=result["stages"]
    if key=="06E":
        out.update(maize_mechanics(rows,hz,result["items"]))
    else:
        if "heat" in rows[0]:
            out["thermal_ledger"]=calorimetry(rows)
        if "cloth_uptake_ml" in rows[0].get("metrics",{}):
            out["wipe_motion"]=counter_motion(rows)
            out["empty_before_wash"]=bowl_departures(rows)
        if "hydrostatics" in rows[0]:
            out["hydrostatic_ledger"]=liquid_forces(rows,hz)
            if "stir" in out:
                out["stir"]["gap"]="Measured immersion and buoyancy. Fine-scale mixing and drag remain uncalibrated."
        elif "heat" in rows[0]:
            result["missing_fields"].append("buoyancy and displacement coupling")



def bowl_departures(rows):
    """Report retained cargo independently of the ladle's residual broth."""
    def contacts(row):
        return sorted({piece for pair,v in row["contacts_Ns"].items()
                       for piece in pair.split("/") if piece in FOOD and LADLE in pair.split("/") and v>0})
    visits=[]
    for bowl in sorted(BOWLS):
        gains=[i for i in range(1,len(rows)) if
               rows[i]["liquid_ml"]["bowls"][bowl]-rows[i-1]["liquid_ml"]["bowls"][bowl]>.05]
        if not gains:
            continue
        # This is a diagnostic comparison of the first departure after the
        # principal pour. Public goals allow more than one visit.
        exit_index=next((i for i in range(gains[0]+1,len(rows))
              if dist(rows[i]["xyz_m"][LADLE][:2],rows[i]["xyz_m"][bowl][:2])>.098),
              len(rows)-1)
        peak=max(rows[gains[0]:exit_index+1],key=lambda row:row["metrics"]["ladle_pitch_deg"])
        departure=rows[exit_index]
        visits.append(dict(bowl=bowl,max_degrees=round(peak["metrics"]["ladle_pitch_deg"],3),
                           tilt_peak_s=peak["time_s"],departure_s=departure["time_s"],
                           touching_ladle_on_departure=contacts(departure)))
    rinsing=[r for a,r in zip(rows,rows[1:]) if
             r["metrics"]["wash_ml"]>a["metrics"]["wash_ml"]+.001]
    wet=sorted(set(n for r in rinsing for n in contacts(r)))
    retained=contacts(rows[-1])
    return check(bool(rinsing) and not wet and not retained,contacts_during_wash=wet,
                 first_wash_s=rinsing[0]["time_s"] if rinsing else None,
                 at_rest=retained,visits=visits)
