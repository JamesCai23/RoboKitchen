"""Replay measured food properties before contact aliases are collapsed."""
from math import acos, degrees, dist, exp, hypot, pi, sin

from .observers import contact, impulse, local, point, test, xyz
from .scoring import require
from .liquid_checks import film


def maize(rows,hz):
    """One oil pickup per tortilla. The rest transfers only under sliding contact."""
    blade,rest,cloth="SlottedBlade","StoneRest","LinenPad"
    foods=tuple("Tortilla"+str(i) for i in range(6))
    oil={rest:.35,blade:.018,cloth:0.,**dict.fromkeys(foods,.04)}
    heat={"Comal":86.,blade:25.,"CornPlateA":23.,"CornPlateB":23.,**dict.fromkeys(foods,65.)}
    cap={"Comal":1100.,blade:88.,"CornPlateA":390.,"CornPlateB":390.}
    seen=set()
    oil_error=heat_error=0.
    slip={rest:0.,blade:0.}
    angles=0.
    previous=rows[0]
    for index,r in enumerate(rows):
        require(oil.keys()==r["grease_g"].keys(),"maize:oil_actor")
        dt=(1./hz if index else 0.)
        for n in foods:
            for other,c in cap.items():
                if impulse(r,n,other)>0.:
                    flow=.77*(heat[other]-heat[n])*dt
                    heat[n]+=flow/62.
                    heat[other]-=flow/c
            if impulse(r,blade,n)>0. and n not in seen:
                seen.add(n)
                oil[n]-=.016
                oil[blade]+=.016
            for leaf in (n+"Toe",n+"Heel"):
                a=sum(x[2]*y[2] for x,y in zip(r["rot"][n],r["rot"][leaf]))
                fold=degrees(acos(min(1.,max(-1.,a))))
                angles=max(angles,abs(fold-r["flexures"][leaf]["angle_deg"]))
        for n in heat:
            heat[n]+=(22.-heat[n])*dt/(270. if n=="Comal" else 165.)
            heat_error=max(heat_error,abs(heat[n]-r["temperature_C"][n]))
            if n in foods:
                heat_error=max(heat_error,abs(heat[n]-r["temperature_C"][n+"Toe"]),
                               abs(heat[n]-r["temperature_C"][n+"Heel"]))
        for actor in (rest,blade):
            if impulse(r,actor,cloth)>.0001:
                def relative(frame):
                    return [a-b for a,b in zip(xyz(frame,actor)[:2],xyz(frame,cloth)[:2])]
                travel=min(.012,dist(relative(r),relative(previous)))
                slip[actor]+=travel
                removed=oil[actor]*(1.-exp(-travel/.020))
                oil[actor]-=removed
                oil[cloth]+=removed
        oil_error=max(oil_error,max(abs(v-r["grease_g"][n]) for n,v in oil.items()))
        previous=r
    return {
        "grease_slip":test(oil_error<1e-5 and min(slip.values())>.01 and
                max(oil[rest],oil[blade])<=.01,loaded_sheets=len(seen),
                peak_error_g=oil_error,final_g=oil,slip_m=slip),
        "seam_angles":test(angles<.001,peak_error_deg=angles),
        "plate_heat":test(heat_error<.001,max_temperature_error_C=heat_error)
    }


def check_seams(rows,bounds):
    """Measure both ends of the actual hinge chords from USD collision extents."""
    peak=error=0.
    sampled=0
    tears=set()
    for n in ("Tortilla"+str(i) for i in range(6)):
        for side in ("Toe","Heel"):
            leaf=n+side
            lo,hi=bounds[leaf][0]
            y=bounds[leaf][1][1 if side=="Toe" else 0]
            require(abs(abs(y)-.030)<.0001,"geometry:unexpected_hinge")
            chord=(hi-lo)*1000.
            for r in rows:
                recorded=r["flexures"][leaf]
                ends=[(x,y,0.) for x in (lo,hi)]
                aperture=1000.*max(dist(point(r,n,v),point(r,leaf,v)) for v in ends)
                dot=sum(u[2]*v[2] for u,v in zip(r["rot"][n],r["rot"][leaf]))
                opened=degrees(acos(min(1.,max(-1.,dot))))>25. or aperture>2.
                if opened:tears.add(leaf)
                error=max(error,abs(recorded["chord_mm"]-chord),
                          abs(recorded["aperture_mm"]-aperture),
                          abs(recorded["open_length_mm"]-chord*int(opened)))
                peak=max(peak,aperture)
                sampled+=1
    return test(error<.001 and not tears,peak_error_mm=error,open=sorted(tears),
                sampled=sampled,max_aperture_mm=peak)


def stock_energy(rows):
    """Recover sensible heat from every observed body and broth reservoir."""
    capacity={"CounterCloth":160.,"ChowderPot":1375.,"SoupLadle":129.,
              "SpoonRest":182.,"WashBasin":1520.*4.18+265.,
              **{"Serving"+str(i):250. for i in range(3)}}
    for n,item in rows[0]["pieces"].items():
        capacity[n]=3.740*item["mass_g"]
    missing=error=0.
    for r in rows:
        h=r["heat"]
        f=r["liquid_ml"]
        energy=sum(c*r["temperature_C"][n] for n,c in capacity.items())
        unknown=0.
        for n,v in {"ChowderPot":f["pot"],"SoupLadle":f["cup"],**f["bowls"]}.items():
            if v>.05:
                energy+=4.18*h["liquid_C"][n]*v
            elif v>0.:
                # The trace censors under 0.05 mL of liquid. Its temperature
                # is bounded by the hottest stock, without assuming zero heat.
                unknown+=4.18*74.*v
        missing=max(missing,unknown)
        error=max(error,energy-h["stored_J"],h["stored_J"]-energy-unknown,
                  abs(h["initial_J"]-h["ambient_J"]-h["spilled_J"]-h["stored_J"]))
    return test(error<.025,peak_error_J=error,max_unobserved_heat_J=missing)


def broth_motion(rows,hz):
    """Measure submerged stirring, swept washing volume and residual film."""
    # Area of the rounded 39 x 111 mm opening. Each 14 mm corner is
    # represented by eleven segments, matching the rigid rim.
    area=.039*.111-.014**2*(4.-22.*sin(pi/22.))
    ladle="SoupLadle"
    stirred=rinse=water=soil=agitation=error=0.
    for previous,r in zip(rows,rows[1:]):
        p=xyz(r,ladle)
        q=xyz(previous,ladle)
        f=r["liquid_ml"]
        m=r["metrics"]
        if abs(p[0]+1.251)<.143 and abs(p[1]-.157)<.135 and p[2]<.976:
            stirred+=dist(p[:2],q[:2])
            agitation=min(.003,agitation+.02*dist(p,q))
        agitation*=exp(-1./(hz*.75))
        if f["cup"]>previous["liquid_ml"]["cup"]+.001 or (
            dist(f["outlet_m"][:2],xyz(r,"ChowderPot")[:2])<.184 and
            f["level_m"]["ChowderPot"]>f["outlet_m"][2] and r["rot"][ladle][2][2]>.75):
            soil=1.
        dx,dy=abs(p[0]+1.565),abs(p[1]-.110)
        if dx<.056 and dy<.087 and p[2]<.975 and r["rot"][ladle][2][2]>.86:
            rinse+=1./hz
            soil*=exp(-1./(hz*.25))
        if dx<.054 and dy<.085 and p[2]<.973:
            water=min(1520.,water+abs(p[2]-q[2])*area*1.e6)
        error=max(error,abs(m["stir_path_mm"]-stirred*1000.),abs(m["wash_ml"]-water),
                  abs(f["rinse_s"]-rinse),abs(m["ladle_soil_g"]-.25*soil),
                  abs(f["remaining_soil"]-soil),abs(r["fluid_agitation"]-agitation))
    return test(error<=.001 and stirred>=.05 and rinse>=1. and water>=10 and soil*.25<=.01,
                path_mm=stirred*1000.,immersion_s=rinse,water_ml=water,residual_g=soil*.25,
                peak_error=error)


def raw_material(key,rows,hz):
    first=rows[0]
    if key=="06E" and first.get("griddle_revision")=="pierced-steel-v1":
        return maize(rows,hz)
    out={}
    if key=="09E":
        if "heat" in first:out["stock_energy"]=stock_energy(rows)
        if "counter_spots_ml" in first:out["counter_film"]=film(rows,hz,True)
        if "hydrostatics" in first:out["wash_and_stir"]=broth_motion(rows,hz)
    return out
