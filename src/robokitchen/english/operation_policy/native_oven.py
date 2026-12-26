"""Independently close the oven heat and moisture balances, with tray contacts."""
from math import dist, exp
from .observers import (contact, elapsed, first, gripped, impulse, inclination,
                        longest, peak_travel, supported, test, xyz)


def on_rail(r,actor):
    if actor in ("ColdDish","HotSupper"):
        position=(1.44,.324,.5195)
        support=sum(impulse(r,actor,"Round"+str(i)) for i in range(36,58))
    elif actor=="LowBake":
        position=(0.,.318,.4215)
        support=impulse(r,actor,"Rack_shape")
    else:
        position=(0.,.334,.619)
        support=impulse(r,actor,"UpperGrid")
    return dist(xyz(r,actor),position)<.022 and r["rot"][actor][2][2]>.987 and support>.001


def energies(rows,hz,trays,door):
    # Capacities in J/K, heat-transfer coefficients in W/K.
    maximum=vent_error=readout=0.
    loss=net=0.
    heat={n:0. for n in trays}
    initial=rows[0]["oven"]
    for prev,r in zip(rows,rows[1:]):
        o,b=prev["oven"],r["oven"]
        air,metal=o["air_C"],o["rack_C"]
        angle=r["fraction"][door]
        power=(b["electric_J"]-o["electric_J"])*hz
        expected=2900.*r["fraction"]["Bake"] if air<265. else 0.
        maximum=max(maximum,abs(power-expected)/hz)
        vent_error=max(vent_error,abs(o["steam_g"]*exp(-.245*angle/hz)-b["steam_g"]),
                       abs(initial["steam_g"]-b["steam_g"]-b["vented_g"]))
        loss=(8.+125.*angle)*(air-22.)/hz
        flux=(5.*(air-metal)+.78*5.67e-8*.28*((air+273.15)**4-(metal+273.15)**4))/hz
        air+=(power/hz-loss-flux)/3100.
        metal+=flux/640.
        # Both trays see the same node temperatures during one tick.
        exchange_air,exchange_metal=air,metal
        for n in trays:
            x,y,z=xyz(r,n)
            inside=abs(x-(1.44 if door=="Roaster" else 0.))<.224 and .086<y<.495 and .20<z<.722
            cold=prev["temperature_C"][n]
            delta=r["temperature_C"][n]-cold
            tray_Q=(1540. if n=="HotSupper" else 194.)*delta
            air_Q=(2.6*(exchange_air-cold) if inside else 1.35*(22.-cold))/hz
            metal_Q=5.3*(exchange_metal-cold)/hz if on_rail(r,n) else 0.
            record=b["exchange"][n]
            maximum=max(maximum,abs(tray_Q-air_Q-metal_Q),abs(air_Q-record["conv_J"]),
                        abs(metal_Q-record["contact_J"]))
            heat[n]+=metal_Q
            if inside:air-=air_Q/3100.
            metal-=metal_Q/640.
        maximum=max(maximum,abs(air-b["air_C"])*3100.,abs(metal-b["rack_C"])*640.)
        readout=max(readout,abs(b["display_C"][0]-b["air_C"]),abs(b["display_C"][1]-b["rack_C"]))
    return test(maximum<=.001 and vent_error<.0001 and readout<=.5001,
        max_heat_error_J=maximum,max_vent_error_g=vent_error,max_meter_error_C=readout,
        contact_heat_J=heat,electric_J=rows[-1]["oven"]["electric_J"]-initial["electric_J"])


def stages_for(key,rows,hz,tail):
    warm=key=="10M"
    a,b=("HotSupper","ColdDish") if warm else ("LowBake","HighBake")
    door="Roaster" if warm else "Door"
    span=64. if warm else 59.
    first_lift=first(rows,lambda r:gripped(r,a+"Mitts"))
    second_lift=first(rows,lambda r:gripped(r,b+"Mitts"))
    power=first(rows,lambda r:r["fraction"]["Bake"]>.001)
    out={}
    out["heat_balance"]=energies(rows,hz,(a,b),door)
    out["oven_interlock"]=test(not any(r["fraction"][door]>.01 and
        r["fraction"]["Bake"]>.01 for r in rows) and all(r["raw"][door]*span<=2
        and r["fraction"]["Bake"]==0. for r in tail))
    for n in (a,b):
        duration=longest(rows,lambda r:gripped(r,n+"Mitts") and xyz(r,n)[2]>1.02 and
                         impulse(r,n,n+"Mitts")*hz>.24)
        out[n+"_mitts"]=test(duration>=.2999 and not any(gripped(r,n) or
              impulse(r,n,door)>.006 or inclination(r,n)>16. for r in rows),lift_s=duration)
    if warm:
        park=first(rows,lambda r:contact(r,a,"CorkPad"))
        duration=longest(rows[park:second_lift],lambda r:10<=r["raw"][door]*span<=60 and
                         r["oven"]["steam_g"]<=6 and r["oven"]["rack_C"]>=55)
        peak=max(r["oven"]["steam_g"] for r in tail)
        out["dry_unload"]=test(0<first_lift<park<second_lift<len(rows) and
             any(on_rail(r,a) for r in rows[:first_lift]) and
             any(gripped(r,"DampPad") for r in rows[:first_lift]) and
             dist(xyz(rows[first_lift],"DampPad"),xyz(rows[0],"DampPad"))>=.075 and
             all(not contact(r,a,"DampPad") for r in rows) and supported(tail,a,"CorkPad",hz))
        out["vent"]=test(duration>=.4999 and rows[0]["oven"]["steam_g"]>=7.8 and
             second_lift<len(rows) and rows[second_lift]["oven"]["steam_g"]<=.95 and peak<=.95,
             clear_in_band_s=duration,final_peak_steam_g=peak)
        minimum=min(r["temperature_C"][b] for r in tail)
        out["residual_heat"]=test(power==len(rows) and abs(out["heat_balance"]["electric_J"])<=.001
            and all(on_rail(r,b) for r in tail) and rows[0]["temperature_C"][b]<=30 and
            minimum>=40 and out["heat_balance"]["contact_heat_J"][b]>0,
            minimum_serving_tray_C=minimum,at_rack_s=elapsed(rows,first(rows,lambda r:on_rail(r,b))))
        gaps=["Residual humidity uses a 12 g reference mass. Validate wet pad condition separately."]
    else:
        def seated(r):
            return dist(xyz(r,"UpperGrid"),(0.,.339,.604))<.017 and all(
                    impulse(r,"UpperGrid",n)>.001 for n in ("LeftRunner","RightRunner"))
        def hot(r):
            return (175<=r["oven"]["air_C"]<=185 and 160<=r["oven"]["rack_C"]<=185 and
                    r["raw"][door]*span<=2.)
        t=first(rows,seated)
        out["seat_cold"]=test(t<power<len(rows) and rows[t]["oven"]["rack_C"]<=40 and
            xyz(rows[0],"UpperGrid")[1]<=.305 and all(seated(r) for r in rows[power:]),
            seated_s=elapsed(rows,t),powered_s=elapsed(rows,power))
        before=longest(rows[power:first_lift],lambda r:hot(r) and
                        not on_rail(r,a) and not on_rail(r,b))
        out["dual_preheat"]=test(before>=.4999,simultaneous_s=before,
            peak_air_C=max(r["oven"]["air_C"] for r in rows[:first_lift] or rows[:1]),
            peak_steel_C=max(r["oven"]["rack_C"] for r in rows[:first_lift] or rows[:1]))
        out["levels"]=test(power<first_lift<second_lift<len(rows) and
            any(on_rail(r,a) for r in rows[first_lift:second_lift]) and
            all(on_rail(r,a) and on_rail(r,b) and xyz(r,b)[2]-xyz(r,a)[2]>=.06 for r in tail))
        recovery=longest(rows[second_lift:],lambda r:hot(r) and on_rail(r,a) and on_rail(r,b))
        out["recover"]=test(recovery>=.9999 and all(hot(r) for r in tail) and
                            any(r["fraction"]["Bake"]>.01 for r in rows[second_lift:]),
                            both_loaded_in_band_s=recovery)
        gaps=["Air, steel and trays are lumped thermal nodes. Verify air bands and rail stops on the asset."]
    return out,gaps
