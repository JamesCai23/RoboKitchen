"""Read newer actor aliases and preserve the source records unchanged."""
from .scoring import require,number


def pilot_view(key,rows):
    if not isinstance(rows[0].get("pieces"),dict):
        return rows
    views=[]
    for r in rows:
        aliases=r["aliases"]
        items=[dict(id=n,source="corn tortilla" if key=="06E" else m["kind"],
                    mass_g=m["mass_g"],dimensions_m=m["dims_m"]) for n,m in r["pieces"].items()]
        names=["CornPlateA","CornPlateB"] if key=="06E" else ["Serving0","Serving1","Serving2"]
        zones={}
        for raw in names:
            name=aliases[raw]
            x,y,z=r["xyz_m"][name]
            w,l,h=r["zones"][name]
            if key=="06E":
                zones[raw]=dict(center_m=[x,y,z],inside_m=[w,l,h])
            else:
                zones[raw]=dict(center_m=[x,y,z-h/2],radius_m=min(w,l)/2,height_m=h)
        impulse={}
        for pair,value in r["contacts_Ns"].items():
            a,b=pair.split("/")
            a=aliases[a] if a in r.get("flexures",{}) else a
            b=aliases[b] if b in r.get("flexures",{}) else b
            if a!=b:
                name="/".join(sorted((a,b)))
                impulse[name]=impulse.get(name,0.)+value
        views.append(dict(r,pieces=items,zones=zones,contacts_Ns=impulse))
    return views


def pilot_extensions(key,rows,hz,tail,report):
    from .native import measured,proxy,hit,BLADE,CLOTH,CRUMBS,REST
    stages=report["stages"]
    last=rows[-1]
    gap=last.get("metrics",{}).get("rest_gap_mm")
    if number(gap):
        park=stages["park"]
        worst=max(r["metrics"]["rest_gap_mm"] for r in tail)
        stages["park"]=measured(park["status"]=="partial" and worst<=2,
            max_gap_mm=worst,max_tilt_deg=park["max_tilt_deg"],support_samples=park["support_samples"])
        report["missing_fields"]=[f for f in report["missing_fields"] if "rest_gap" not in f]
    if key=="06E" and "flexures" in last:
        require(all(len(r["flexures"])==12 for r in rows),"flexures:incomplete")
        length=max(x["open_length_mm"] for r in rows for x in r["flexures"].values())
        stages["tear"]=proxy(length<=2,"Two breakable seams per tortilla. Uncalibrated failure strength.",
                             max_open_mm=length)
        start=sum(rows[0]["grease_g"].values())
        error=max(abs(sum(r["grease_g"].values())-start) for r in rows)
        residual={n:last["grease_g"][n] for n in (BLADE,REST)}
        wipe=stages["clean"]["wipe_contact_s"]
        stages["clean"]=proxy(error<.0001 and max(residual.values())<=.01 and
                               all(t is not None for t in wipe.values()),
                               "Contact and slip oil transfer model requires calibration.",
                               wipe_contact_s=wipe,residual_g=residual,drift_g=error)
        record=last["crumbs"]
        inside=[]
        for c in CRUMBS:
            if (all(lo<=v<=hi for lo,v,hi in zip(record["min_m"],last["xyz_m"][c],record["max_m"]))
                and sum(hit(r,c,"Catch")>0 for r in tail)>=.5*len(tail)):
                inside.append(c)
        touched=stages["scrape"]["blade_contact_s"]
        stages["scrape"]=measured(len(inside)==len(CRUMBS) and all(t is not None for t in touched.values()),
                  blade_contact_s=touched,held_in_catch=inside,
                  collected_g=sum(record["mass_g"][n] for n in inside))
        report["missing_fields"]=["calibrated seam strength and oil-transfer coefficients"]
    if key=="09E" and "fluid_agitation" in last:
        m=last["metrics"]
        peak=max(r["fluid_agitation"] for r in rows)
        stages["stir"]=proxy(m["stir_path_mm"]>=50 and peak>0,
              "Measured submerged travel. Surface response is a model without particle drag.",
              submerged_mm=m["stir_path_mm"],agitation_peak=peak)
        uptake=m["cloth_uptake_ml"]
        wiped=sum(any("CounterCloth" in pair.split("/") and v>0
                      for pair,v in r["contacts_Ns"].items()) for r in rows)
        stages["counter"]=proxy(m["counter_ml"]<=1 and uptake>0 and wiped>0,
            "Contact-based film proxy.",uptake_ml=uptake,wet_ml=m["counter_ml"],contact_samples=wiped)
        stages["wash"]=proxy(m["wash_ml"]>=10 and m["ladle_soil_g"]<=.01 and m["ladle_ml"]<=1,
            "Swept wash volume and immersion-based soil model require calibration.",
            wash_ml=m["wash_ml"],residual_g=m["ladle_soil_g"])
        report["missing_fields"]=["fluid response and film transfer calibration"]
