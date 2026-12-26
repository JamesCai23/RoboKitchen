"""Food, hinge and staging observations for the three cold-storage operations."""
from math import dist, exp, sin, radians
from .observers import (contact, elapsed, first, gripped, impulse, inclination, local,
                        model, peak_travel, point, rotation_travel, supported, test, xyz)


def force(r,n):
    return sum(v for pair,v in r["contacts_Ns"].items() if n in pair.split("/"))


def door(rows,tail,name,width):
    # Compare the measured final rotation with the actual excursion, independent
    # of the target drive. The reference pose can be slightly ajar at rest.
    angles=[rotation_travel(r["rot"][name],rows[-1]["rot"][name]) for r in rows]
    mismatch=max(abs(a-abs(r["metrics"]["door_deg"]-rows[-1]["metrics"]["door_deg"]))
                 for a,r in zip(angles,rows))
    gap=max(abs(sin(radians(r["metrics"]["door_deg"])))*width*1000. for r in tail)
    return test(max(angles)>25 and mismatch<1. and gap<=2. and all(
        r["metrics"]["door_deg"]<=2 for r in tail),max_excursion_deg=max(angles),
        angle_error_deg=mismatch,terminal_gap_mm=gap)


def unpack(rows,hz,tail):
    base="FoldingBase"
    eggs=["MarketEgg"+str(i) for i in range(6)]
    tomatoes=["VineTomato"+str(i) for i in range(4)]
    loaf="SeedLoaf"
    walls=["WestPanel","EastPanel","NorthPanel","SouthPanel"]
    foods=eggs+tomatoes+[loaf]
    def inside(r,n):
        x,y,z=local(r,n,base)
        return abs(x)<.224 and abs(y)<.147 and -.002<z<.155
    def fold(r):
        return max(xyz(r,n)[2]-xyz(r,base)[2]+
           abs(r["rot"][n][2][2])*(.132 if i<2 else .119)+.004 for i,n in enumerate(walls))
    def braced(r):
        return sum(impulse(r,n,"BagBrace") for n in walls[2:])*hz>.12
    exits={n:first(rows,lambda r:not inside(r,n)) for n in foods}
    bare=[n for n,i in exits.items() if i==len(rows) or i<1 or
          not any(braced(r) for r in rows[max(0,i-2):i+1])]
    max_egg=max(force(r,n) for r in rows for n in eggs)
    high=compression=error=0.
    for r in rows[1:]:
        raw=100.*force(r,loaf)*hz/(1350.*.079)
        compression+=(raw-compression)*(1.-exp(-1./(.095*hz)))
        high=max(high,compression)
        error=max(error,abs(compression-r["metrics"]["current_compression_pct"]))
    sockets={n:[i for i in range(6) if supported(tail,n,"Socket"+str(i),hz)] for n in eggs}
    folded=first(rows,lambda r:fold(r)<=.045)
    return {
      "full_bag":test(all(inside(rows[0],n) and any(contact(r,n,base) for r in rows[1:hz//2+1])
                          for n in foods) and fold(rows[0])>=.08),
      "rim":test(not bare and max(exits.values())<folded<len(rows),unsupported=bare,
          extracted_s={n:elapsed(rows,i) for n,i in exits.items()},folded_s=elapsed(rows,folded)),
      "fragile_loads":test(max_egg<=.218 and high<=15 and error<=.001,
          peak_shell_Ns=max_egg,max_bread_compression_pct=high,error_pct=error),
      "sockets":test(all(len(x)==1 for x in sockets.values()) and
          len({i for x in sockets.values() for i in x})==6,supports=sockets),
      "sort_and_fold":test(all(supported(tail,n,"ProduceBowl",hz) for n in tomatoes)
          and supported(tail,loaf,"BreadKeeper",hz) and supported(tail,base,"FoldShelf",hz)
          and all(fold(r)<=.045 and all(not inside(r,n) for n in foods) for r in tail)),
      "hinge":door(rows,tail,"fridge",.805)
    },["Bag-panel bending, shell fracture and loaf compression are proxies. Opposing seal contact needs inspection."]


def shelf(rows,hz,tail):
    leaker,good,holder,shelf="ColdStock0","ColdStock1","EggHolder","HalfShelf"
    eggs=["Egg"+str(i) for i in range(6)]
    def in_rails(r):
        return (dist(xyz(r,shelf),(1.397,2.359,.9015))<.014 and
                all(impulse(r,shelf,n)>.002 for n in ("RunnerL","RunnerR")))
    isolated=first(rows,lambda r:contact(r,leaker,"SpillCup"))
    parked=first(rows,lambda r:contact(r,good,"CleanTray") and contact(r,holder,"CleanTray"))
    removed=first(rows,lambda r:xyz(r,shelf)[1]<=2.209)
    rinse=first(rows,lambda r:r["metrics"]["rinse_ml"]>.001)
    restored=first(rows,in_rails,removed)
    final=rows[-1]["metrics"]
    def dairy(m):
        return sum(m[n+"_g"] for n in ("leaker","milk","first_blot","sleeve","isolated","washed"))
    start=dairy(rows[0]["metrics"])
    max_loss=max_water=0.
    unsupported=0
    min_egg=10.
    for a,b in zip(rows,rows[1:]):
        x,y=a["metrics"],b["metrics"]
        max_loss=max(max_loss,abs(dairy(y)-start),abs(y["shelf_milk_ml"]*1.03-y["milk_g"]))
        max_water=max(max_water,abs(y["rinse_ml"]-y["water_ml"]-y["drained_ml"]-y["cloth_ml"]),
                      abs(y["water_ml"]-y["shelf_water_ml"]))
        patch=point(b,shelf,(-.054,-.125,.014))
        if y["milk_g"]>.05*1.03:
            min_egg=min(min_egg,min(dist(xyz(b,n),patch) for n in eggs))
        if y["rinse_ml"]>x["rinse_ml"]+.001:
            unsupported+=int(dist(patch[:2],(.765,.403))>.06 or not .926<patch[2]<1.225
              or b["rot"][shelf][2][2]<=.94 or
              abs(y["rinse_ml"]-x["rinse_ml"]-y["tap_ml_s"]/hz)>.001)
        if y["cloth_ml"]>x["cloth_ml"]+.0001 or y["first_blot_g"]>x["first_blot_g"]+.0001:
            unsupported+=int(not contact(b,shelf,"Towel"))
        if y["isolated_g"]>x["isolated_g"]+.0001:
            unsupported+=int(not contact(b,leaker,"SpillCup"))
        unsupported+=int(any(y[n]<x[n]-.001 for n in
           ("washed_g","first_blot_g","isolated_g","sleeve_g","cloth_ml","drained_ml","rinse_ml")))
    return {
        "isolate_stock":test(0<isolated<parked<removed<rinse<restored<len(rows)
            and supported(tail,leaker,"SpillCup",hz) and not any(contact(r,leaker,shelf) for r in tail),
            sequence_s=[elapsed(rows,i) for i in (isolated,parked,removed,rinse,restored)]),
        "film_ledger":test(max_loss<=.001 and max_water<=.001 and not unsupported
            and final["rinse_ml"]>=150 and final["first_blot_g"]>=4.*1.03
            and final["milk_g"]<=.103 and final["isolated_g"]>0,
            milk_error_g=max_loss,water_error_ml=max_water,invalid_transfers=unsupported,
            wash_ml=final["rinse_ml"],blotted_milk_g=final["first_blot_g"]),
        "dry_before_install":test(restored<len(rows) and all(
            r["metrics"]["water_ml"]<=1 and r["metrics"]["milk_g"]<=.103 for r in rows[restored:]),
            water_ml=final["water_ml"]),
        "protected_eggs":test(min_egg>=.074 and max(force(r,n) for r in rows for n in eggs)<=.35
            and all(supported(tail,n,holder,hz) for n in eggs),minimum_clearance_mm=min_egg*1000),
        "reinstall":test(all(in_rails(r) for r in tail) and supported(tail,holder,shelf,hz)
            and supported(tail,good,shelf,hz) and not any(contact(r,shelf,n) for n in (good,holder)
                                                            for r in rows[removed:restored])),
        "hinge":door(rows,tail,"Chiller",.59)
    },["Contamination and absorption use a local film model. Egg-shell damage is based on interval impulse."]


def rotate(rows,hz,tail):
    old,a,b,veg,crate="ColdStock0","Milk18","Milk20","Napa","DeliveryTote"
    hold=lambda r:all(contact(r,n,"Collider11") for n in (old,a,b)) and contact(r,veg,"Collider9")
    advance=first(rows,lambda r:xyz(rows[0],old)[0]-xyz(r,old)[0]>.04 and contact(r,old,"Collider11"))
    delivered=first(rows,hold)
    door_closed=first(rows,lambda r:r["raw"]["FreshDoor"]<.01)
    crate_out=first(rows,lambda r:xyz(r,crate)[0]+.228<=1.754)
    depths=[min(xyz(r,a)[0]-xyz(r,old)[0],xyz(r,b)[0]-xyz(r,a)[0]) for r in tail]
    dates={old:12,a:18,b:20}
    peak=max(max(0.,force(r,veg)*hz-.642*9.81) for r in rows)*100./(2800.*.12)
    clearance=min(1.754-xyz(r,"robot_base")[0]-.42 for r in tail)
    return {
        "open_delivery":test(65.<=rows[0]["raw"]["FreshDoor"]*90<=115 and
            point(rows[0],"FreshDoor",(0.,.34,0.))[0]<2.538 and
            max(xyz(rows[0],"robot_base")[0]+.42,xyz(rows[0],crate)[0]+.228)-1.754>=.2 and
            all(any(contact(r,n,crate) for r in rows[1:hz//2+1]) for n in (a,b,veg))),
        "expiry_rotation":test(0<advance<delivered<door_closed<=crate_out<len(rows)
            and all(r["metrics"]["dates"]==dates for r in rows)
            and min(depths)>=.020 and all(hold(r) for r in tail),min_separation_mm=min(depths)*1000.,
            event_s=[elapsed(rows,i) for i in (advance,delivered,door_closed,crate_out)]),
        "crush":test(peak<=15 and all(not contact(r,n,"FreshDoor") for r in rows
            for n in (old,a,b,veg)),peak_compression_pct=peak),
        "clear_aisle":test(clearance>=.05 and supported(tail,crate,"Collider1",hz) and
            all(dist(xyz(r,crate),(1.412,-2.967,.915))<=.015 and
            point(r,"FreshDoor",(0.,.34,0.))[0]>=2.538 and
            all(not contact(r,crate,n) for n in (old,a,b,veg)) for r in tail),
            base_clearance_mm=clearance*1000.),
        "hinge":door(rows,tail,"FreshDoor",.35)
    },["Inspect expiry marks in RGB. A rectangular base and leaf-spring compression approximate true clearances."]


def stages_for(key,rows,hz,tail):
    return {"01E":unpack,"07E":shelf,"10E":rotate}[key](rows,hz,tail)
