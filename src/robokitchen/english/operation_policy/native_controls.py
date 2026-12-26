"""In-memory observation perturbations. Physical interventions live in paired.py.

Keep action labels, final scores, inventories and all unrelated signals fixed.
Only a passing native claim that turns into a measured failure counts.
"""
from .contracts import S
from .native import PILOTS, domain
from .cut_checks import CUT_TASKS

# (target claim, actor pair). Removing a pair never changes scalar summaries.
PAIRS={
    "01E":(("sort_and_fold","SeedLoaf","BreadKeeper"),("rim","BagBrace",None)),
    "01M":(("recover_eight","Button7","Colander"),("waste_cup","Pulp0","ScrapReceiver")),
    "01P":(("clean_knife","Knife0","PreBasket"),),
    "02E":(("peelings","Ribbon1","Trimmings"),),
    "02M":(("strainer_brush","FilterDisk","BristleBrush"),("slots","FilterDisk","Funnel")),
    "02P":(("stack_0","SteamInsert0","Steamer0"),("stack_1","Lid1","Steamer1")),
    "03E":(("allocation","Slice0_00",None),),
    "03M":(("locked_filter","SumpScreen","SlideBasket0"),("arm_path","CrossLadle","LadleCradle")),
    "03P":(("spin_b","outer_bowl","spinner_lid"),("dry_boxes","Leafb7","BoxB")),
    "04E":(("allocation","Slice1_00",None),),
    "04M":(("scrape_each","SidePlateC","PlateScraper"),("load_lower","SoupKettle","Rack0")),
    "04P":(("wipe_mat","MatCloth","Board"),("source_cap_0","SourceCapA","ChickenPackA")),
    "05E":(("blot","Sheet0",None),),
    "05M":(("StemB_invert","StemB","RibMat"),("sorted_dishes","SteelA","SlideBasket0")),
    "05P":(("cover_1","Cover1","Order1"),("spares","OtherPear","ProduceDrawer")),
    "06M":(("dual_hold","Casserole","Rust80"),("Saute_location","Saute","Jade52")),
    "06P":(("rear_pass","CarryTray","RearBay"),("balance","CarryTray","ExistingLoad")),
    "07E":(("film_ledger","Towel","HalfShelf"),("reinstall","HalfShelf","RunnerL")),
    "07M":(("Saucier_energy","Saucier","BlackGlassContact"),("AlloyPan_location","AlloyPan","TwinDrainer")),
    "07P":(("allocation","Spear7",None),),
    "08E":(("MeatBoard_scrub","MeatBoard","AmberBrush"),("protect_dishes","Tableware","CleanRack")),
    "08M":(("wipe_route","DryPad",None),("measure_return","Graduate",None)),
    "08P":(("separate_sinks","FinishBasket","SecondSink"),("cover_1","Cover1","Order1")),
    "09M":(("LowBake_mitts","LowBake","LowBakeMitts"),("heat_balance","HighBake","UpperGrid")),
    "09P":(("Parcel2_inventory","Parcel2","Rice2_8"),("Parcel1_delivery","Parcel1","Bay1")),
    "10E":(("clear_aisle","DeliveryTote","Collider1"),("open_delivery","Milk20","DeliveryTote")),
    "10M":(("ColdDish_mitts","ColdDish","ColdDishMitts"),("dry_unload","HotSupper","CorkPad")),
    "10P":(("cover_0","Cover0","Order0"),("net_1","Order1","Platform1")),
}
# A small one-frame excursion challenges energy, volume or residue closure.
LEDGERS={
    "01E":("fragile_loads","metrics","current_compression_pct"),
    "01M":("basin_ledger","basin","drained_ml"),
    "01P":("spray_ledger","metrics","drain_ml"),
    "02M":("filter_flux","water_ledger","supplied_ml"),
    "02P":("volume_ledger","metrics","source_ml"),
    "03M":("clean_filter","metrics","filter_scraps_g"),
    "03P":("spin_ledger","metrics","drained_ml"),
    "04M":("scrape_each","metrics","caddy_g"),
    "04P":("wipe_mat","metrics","soil_g"),
    "05E":("extraction_ledger","metrics","blot_N"),
    "05M":("StemB_rinse","metrics","glass_soil_g","StemB"),
    "06M":("Casserole_energy","temperature_C","Casserole"),
    "07E":("film_ledger","metrics","water_ml"),
    "07M":("Saucier_energy","temperature_C","Saucier"),
    "07P":("spray_ledger","metrics","drain_ml"),
    "08E":("HerbBoard_scrub","boards","HerbBoard","oil_g"),
    "08M":("volume_ledger","metrics","source_ml"),
    "08P":("spray_ledger","metrics","drain_ml"),
    "09M":("heat_balance","oven","electric_J"),
    "10M":("heat_balance","oven","steam_g"),
    "10P":("food_temperature","temperature_C","Round0_00"),
}
if set(PAIRS)|set(PILOTS)!=set(S):
    raise RuntimeError("Each task needs a native observation control.")


def remove(rows, actor, other):
    changed=[]
    for r in rows:
        c=r["contacts_Ns"]
        drop=[k for k in c if actor in k.split("/") and (other is None or other in k.split("/"))]
        changed.append(dict(r,contacts_Ns={k:v for k,v in c.items() if k not in drop}) if drop else r)
    return changed


def drift(item, path):
    if not path:return item+1.
    name,*rest=path
    if isinstance(item,list):
        values=item.copy()
        values[name]=drift(item[name],rest)
        return values
    return {**item,name:drift(item[name],rest)}


def native_tests(key,rows,baseline):
    if key in PILOTS:
        from .counterfactuals import review
        from .native_material import raw_material
        data=review(key,rows)
        results=data["observational_mutations"]
        base=baseline["stages"]
        hz=base["clock"]["sample_hz"]
        changes={
            "06E":(("unheated_plate","plate_heat","temperature_C","CornPlateA"),
                   ("altered_oil_pickup","grease_slip","grease_g","Tortilla0"),
                   ("unreported_fold","seam_angles","flexures","Tortilla5Toe","angle_deg")),
            "09E":(("lost_stock_energy","stock_energy","temperature_C","Serving0"),
                    ("uncoupled_wash","wash_and_stir","liquid_ml","rinse_s"),
                    ("missing_surface_drop","counter_film","counter_spots_ml",2))}
        for name,target,*path in changes[key]:
            if target not in base:continue
            changed=list(rows)
            changed[-1]=drift(rows[-1],path)
            status=raw_material(key,changed,hz)[target]["status"]
            before=base[target]["status"]
            results[name]=dict(target=target,before=before,after=status,
                outcome=("inconclusive" if before!="pass" else
                         "rejected" if status=="fail" else "escaped"))
        altered=[dict(r,phase="success",progress=1.,reward=100.,passed=True) for r in rows]
        clean=all(base[n]==stage for n,stage in raw_material(key,altered,hz).items())
        return results,data["label_independent"] and clean
    base=baseline["stages"]
    hz=base["clock"]["sample_hz"]
    width=hz*(5 if key=="06M" else 1)+1
    def run(obs):
        return domain(key,obs,hz,obs[-width:])[0]
    results={}
    def challenge(name,target,obs):
        before=base[target]["status"]
        # A bad trace is inconclusive, never a successful rejection.
        after=run(obs)[target]["status"]
        outcome=("inconclusive" if before!="pass" else
                 "rejected" if after=="fail" else "escaped")
        results[name]=dict(target=target,before=before,after=after,outcome=outcome)
    for target,n,other in PAIRS[key]:
        challenge("remove_"+n+"_"+(other or "contacts"),target,remove(rows,n,other))
    if key in CUT_TASKS:
        tool=next(iter(base["cut_path"]["presses"].values()))["actor"]
        challenge("uncoupled_cutter","cut_path",remove(rows,tool,None))
    if key in LEDGERS:
        target,*path=LEDGERS[key]
        revised=list(rows)
        revised[-1]=drift(rows[-1],path)
        challenge("ledger_drift",target,revised)
    replay=run([dict(r,phase="success",progress=1.,reward=100.,passed=True) for r in rows])
    return results,all(base[n]==stage for n,stage in replay.items())
