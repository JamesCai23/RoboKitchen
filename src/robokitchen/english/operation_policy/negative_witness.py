"""Mechanism-specific evidence for the thirty executed n1 interventions.

Each failure must be absent from the positive baseline, present in a complete
second simulation and witnessed by the original actor IDs or sensor channels.
A broken stream, an exception or an unsuccessful reset never counts.
"""
from math import dist
from .contracts import S
from .observers import contact, gripped, impulse, inclination, peak_travel, supported, xyz
from .native_oven import on_rail


# The first name is the mandatory failed claim. Other names are narrowly
# enumerated consequences of the same physical action. Any unexplained native
# failure in the negative trial remains a pairing issue.
FAILURES={
    "01E":("sort_and_fold",),
    "01M":("recover_eight",),
    "01P":("clean_knife",),
    "02E":("allocation","material"),
    "02M":("pulp_balance","filter_flux"),
    "02P":("individual_marks","stack_1"),
    "03E":("allocation","material","squash"),
    "03M":("clean_filter",),
    "03P":("spin_b","dry_boxes"),
    "04E":("allocation","material"),
    "04M":("scrape_each",),
    "04P":("wipe_mat",),
    "05E":("blot",),
    "05M":("StemB_rinse",),
    "05P":("cover_1",),
    "06E":("served","loaded_lift","edge_under","blade_entry_per_piece"),
    "06M":("dual_hold",),
    "06P":("rear_pass","cross_aisle"),
    "07E":("dry_before_install",),
    "07M":("simultaneous_transfer","Saucier_location","Saucier_power","Saucier_exclusive",
           "bounded_assist"),
    "07P":("allocation","material"),
    "08E":("MeatBoard_scrub","MeatBoard_rinse","HerbBoard_rinse"),
    "08M":("individual_marks","measure_return","directed_pours"),
    "08P":("separate_sinks","stock_wash"),
    "09E":("served","portions","loaded_lift","thermal_ledger","wipe_motion"),
    "09M":("dual_preheat","levels","recover","LowBake_mitts","HighBake_mitts"),
    "09P":("Parcel2_inventory","Parcel2_net","all_food","bounded_assist"),
    "10E":("expiry_rotation",),
    "10M":("residual_heat",),
    "10P":("shelf_1",)
}
LEFT={"02E":"Round0_11","03E":"Slice0_00","04E":"Slice1_00","07P":"Spear7"}
if set(FAILURES)!=set(S):raise RuntimeError("Incomplete physical intervention catalog.")


def evidence(ok,**measurements):
    return {"observed":bool(ok),"measurements":measurements}


def witness(key,rows,native):
    """Diagnose the physical symptom, regardless of a run's name or label."""
    stages=native["stages"]
    hz=stages["clock"]["sample_hz"]
    tail=rows[-hz-1:]
    start=rows[0]
    end=rows[-1]
    final=end["metrics"]
    def seated(a,b=None):
        return supported(tail,a,b,hz)
    def passing(*names):
        return all(stages[n]["status"] in ("pass","partial") for n in names)
    def touched(a,b):
        return any(contact(r,a,b) for r in rows)
    def maximum(fn):
        return max(fn(r) for r in rows)
    if key in LEFT:
        actor=LEFT[key]
        quantities=stages["allocation"]["counts"]
        report=stages["material"]
        board=seated(actor,"Board")
        counts={k:sorted(v) for k,v in quantities.items()}
        expected={
            "02E":{"Round":[0,11],"Baton":[0,16]},
            "03E":{"Slice":[5,6]},
            "04E":{"Slice0":[4,4],"Slice1":[3,4]},
            "07P":{"Spear":[3,4],"Baton":[8,8]}
        }[key]
        shortage=report["unaccounted_g"]
        proper=(passing("cut_path","cut_order") and report["missing"]==[actor]
                and not report["uncollected"] and board and counts==expected
                and abs(shortage-start["mass_g"][actor])<=.01)
        if key=="02E":proper &= tuple(quantities["Round"])==(11,0)
        if key=="03E":
            proper &= abs(shortage-45.)<=.1 and all(abs(x-y)<=2.
                     for x,y in zip(sorted(report["edible_g"]),(225.,270.)))
        return evidence(proper,left=report["missing"],on_board=board,missing_g=shortage,
                        orders=quantities,edible_g=report["edible_g"])
    if key=="01E":
        cart=seated("SeedLoaf","Staging")
        in_bin=seated("SeedLoaf","BreadKeeper")
        return evidence(cart and not in_bin and peak_travel(rows,"SeedLoaf")>.10 and
            passing("full_bag","sockets","rim"),on_cart=cart,in_keeper=in_bin)
    if key=="01M":
        recovered=[i for i in range(8) if seated("Button"+str(i),"Colander")]
        left=all(xyz(r,"Button7")[2]<.911 and xyz(r,"Button7")[0]<1.15 for r in tail)
        return evidence(recovered==list(range(7)) and left and seated("Button7")
                and not any(gripped(r,"Button7") for r in rows)
                and passing("waste_cup","drain_test"),recovered=recovered,left_in_basin=left)
    if key=="01P":
        clean=stages["clean_knife"]
        rinse=clean["rinse_after_cut_ml"]
        return evidence(max(rinse.values())==0 and clean["residual_g"]>.02 and
                all(not touched(tool,"PreBasket") for tool in ("Knife0","Knife1")) and
                passing("net_0","net_1","dock_knife","stock_wash"),
                knife_ml=rinse,residual_g=clean["residual_g"])
    if key=="02M":
        pulp=stages["pulp_balance"]
        work=stages["strainer_brush"]["work_J"]
        delivered=end["water_ledger"]["filtered_ml"]+end["water_ledger"]["bypass_ml"]
        return evidence(pulp["remaining_g"]>.02 and pulp["max_error_g"]<.0001 and
            work>0 and delivered>=25 and passing("strainer_brush","jug_film","slots"),
            remaining_g=pulp["remaining_g"],scrub_J=work,test_ml=delivered)
    if key=="02P":
        a,b=stages["individual_marks"]["final_ml"]
        return evidence(a<290 and b>435 and abs(a+b+final["jug_ml"]+final["spill_ml"]-725.)<.01
                and passing("volume_ledger","directed_pours","measure_return","stack_0")
                and all(seated(n,"Steamer1") for n in ("Lid1","SteamInsert1")),
                first_ml=a,second_ml=b,total_ml=a+b)
    if key=="03M":
        at_spout=any(dist(xyz(r,"SumpScreen"),(-1.713,1.51,.987))<.033 and
                     inclination(r,"SumpScreen")<16.3 for r in rows)
        measured=stages["clean_filter"]
        return evidence(at_spout and measured["rinse_ml"]<.001 and measured["peak_error_g"]<.001
                and final["waste_g"]>=.9 and passing("locked_filter","door_catch"),
                at_spout=at_spout,water_ml=measured["rinse_ml"],emptied_g=final["waste_g"])
    if key=="03P":
        first,second=stages["spin_a"],stages["spin_b"]
        return evidence(passing("spin_a","drain_between","spin_ledger","lid_during_spin") and
                30.<second["peak_rpm"]<150. and second["longest_s"]<2. and
                not stages["dry_boxes"]["unsupported"] and not stages["dry_boxes"]["basket"],
                first_s=first["longest_s"],second_s=second["longest_s"],
                second_peak_rpm=second["peak_rpm"],drained_ml=stages["drain_between"]["drained_ml"])
    if key=="04M":
        report=stages["scrape_each"]
        residue=report["remaining_g"]
        passes=report["sweep_m"]
        return evidence(report["max_error_g"]<.001 and residue["SidePlateC"]>.2
            and passes["SidePlateC"]<.001 and all(residue[p]<=.2 and passes[p]>.015
            for p in ("SidePlateA","SidePlateB")) and passing("decant","load_lower"),
            residue_g=residue,swept_m=passes)
    if key=="04P":
        mat=stages["wipe_mat"]
        return evidence(mat["peak_N"]<=.05 and mat["soil_g"]>.02 and mat["peak_error"]<1e-5
            and passing("return_pack_0","return_pack_1","cover_0","cover_1","net_0","net_1"),
            wipe_N=mat["peak_N"],soil_g=mat["soil_g"])
    if key=="05E":
        pad=stages["blot"]
        return evidence(pad["pressure_N"]<.001 and pad["uptake_g"]<.001 and
            passing("extraction_ledger","season","collect","single_layer","allocation"),
            pressure_N=pad["pressure_N"],uptake_g=pad["uptake_g"],liquid_ml=stages["collect"]["liquid_ml"])
    if key=="05M":
        glass=stages["StemB_rinse"]
        soil=final["glass_soil_g"]["StemB"]
        return evidence(passing("StemA_rinse","StemB_invert","sorted_dishes")
                and glass["actual_ml"]<.001 and glass["max_ledger_error"]<.001
                and soil>.02 and peak_travel(rows,"StemB")>.3,rinse_ml=glass["actual_ml"],soil_g=soil)
    if key=="05P":
        missing=not touched("Order1","Cover1")
        move=peak_travel(rows,"Cover1")
        return evidence(missing and move<.015 and passing("cover_0","allocation","spares","cut_path"),
                        no_cover=missing,travel_mm=move*1000.)
    if key=="06E":
        amounts=stages["served"]["counts"]
        servings=[amounts[n].get("corn tortilla",0) for n in ("CornPlateA","CornPlateB")]
        gap=native["items"]["Tortilla5"]
        return evidence(servings==[3,2] and seated("Tortilla5","Comal") and
            stages["loaded_lift"]["carried"]==5 and gap["carry_s"] is None
            and passing("scrape","clean","park"),portions=servings,
            left_on_griddle=seated("Tortilla5","Comal"),carried=stages["loaded_lift"]["carried"])
    if key=="06M":
        peak=maximum(lambda r:r["temperature_C"]["Casserole"])
        temperatures=stages["dual_hold"]["final_C"]
        return evidence(72.<=peak<77. and temperatures["Casserole"]<77. and
            passing("Casserole_location","Saute_location","Casserole_energy","Saute_energy","off"),
            peak_heavy_C=peak,final_C=temperatures)
    if key=="06P":
        peak=maximum(lambda r:xyz(r,"CarryTray")[2]-xyz(start,"CarryTray")[2])
        on_start=seated("CarryTray","PackShelf")
        return evidence(on_start and peak>.05 and not seated("CarryTray","RearBay") and
            passing("allocation","balance") and min(stages["rear_pass"]["bay_error_mm"])>15.,
            lift_mm=peak*1000.,on_start=on_start,bays_mm=stages["rear_pass"]["bay_error_mm"])
    if key=="07E":
        remaining=stages["dry_before_install"]["water_ml"]
        duration=sum(contact(r,"HalfShelf","Towel") and r["metrics"]["rinse_ml"]>0 for r in rows)/hz
        return evidence(remaining>1. and 0<duration<1.5 and passing("reinstall","film_ledger","protected_eggs"),
                        water_ml=remaining,wet_towel_contact_s=duration)
    if key=="07M":
        far=maximum(lambda r:r["hob"]["Saucier"]["received_W"])
        near=maximum(lambda r:r["hob"]["Crepe"]["received_W"])
        offset=stages["Saucier_location"]["max_error_mm"]
        return evidence(offset>=30. and far<.001 and near>20. and
               maximum(lambda r:r["fraction"]["FieldFar"])>.5 and peak_travel(rows,"Saucier")<.015
               and passing("Crepe_location","AlloyPan_location","diagnostic_response","off"),
               near_peak_W=near,far_peak_W=far,far_offset_mm=offset)
    if key=="08E":
        first=end["boards"]["HerbBoard"]["oil_g"]
        second=end["boards"]["MeatBoard"]["oil_g"]
        return evidence(first<=.03<second and passing("HerbBoard_scrub","protect_dishes") and
                not touched("MeatBoard","AmberBrush") and not seated("MeatBoard","DrainFeet"),
                scrubbed_oil_g=first,untreated_oil_g=second)
    if key=="08M":
        first,second=stages["directed_pours"]["transferred_ml"]
        remaining=final["cup_ml"]
        return evidence(145.<=first<=165. and second<=.001 and 195.<=remaining<=215. and
               passing("captured_water","volume_ledger","wipe_route") and seated("Graduate")
               and dist(xyz(end,"Graduate"),xyz(start,"Graduate"))<.008,
               jug_added_ml=first,cup_added_ml=second,cup_retained_ml=remaining)
    if key=="08P":
        rinse=stages["separate_sinks"]
        dirty=stages["stock_wash"]["dirty_cut_frames"]
        return evidence(rinse["dirty_ml"]>=250. and rinse["clean_ml"]<.001 and dirty>0 and
            passing("cut_path","spray_ledger","allocation","cover_0","cover_1"),
            prewash_ml=rinse["dirty_ml"],clean_ml=rinse["clean_ml"],dirty_cut_frames=dirty)
    if key=="09E":
        levels=stages["portions"]["bowls_ml"]
        counts=stages["served"]["counts"]
        complete={"potato":4,"carrot":4}
        return evidence(min(levels[:2])>=20. and levels[2]<.001 and
               counts["Serving0"]==counts["Serving1"]==complete and not counts["Serving2"]
               and stages["loaded_lift"]["carried"]==16 and passing("flow","wash","park","counter","counter_film","stock_energy","wash_and_stir"),
               volumes_ml=levels,vegetables=counts,carried=stages["loaded_lift"]["carried"])
    if key=="09M":
        air=maximum(lambda r:r["oven"]["air_C"])
        metal=maximum(lambda r:r["oven"]["rack_C"])
        heating=sum(r["fraction"]["Bake"]>.01 for r in rows)/hz
        lifted=any(gripped(r,n+"Mitts") or on_rail(r,n)
                   for r in rows for n in ("LowBake","HighBake"))
        return evidence(7.<=heating<=10. and air<175. and metal<160. and
            not lifted and passing("seat_cold","oven_interlock","heat_balance"),
            heat_s=heating,peak_air_C=air,peak_rack_C=metal,loaded=lifted)
    if key=="09P":
        weight=stages["Parcel2_inventory"]["net_g"]
        plated=seated("Rice2_8","Platter2")
        return evidence(abs(weight-120.)<1. and plated and
            abs(start["fresh_kg"]["Rice2_8"]-.03)<1e-5 and
            passing("Parcel1_inventory","Parcel3_inventory","Parcel2_delivery","Parcel2_seal"),
            middle_net_g=weight,on_platter=plated)
    if key=="10E":
        distances=[xyz(r,"Milk18")[0]-xyz(r,"Milk20")[0] for r in tail]
        held=all(seated(n,"Collider11") for n in ("Milk18","Milk20","ColdStock0"))
        return evidence(held and min(distances)>.02 and
                passing("hinge","clear_aisle","crush") and seated("Napa","Collider9"),
                reversed_depth_mm=1000.*min(distances),supported=held)
    if key=="10M":
        temp=end["temperature_C"]["ColdDish"]
        warmed=stages["heat_balance"]["contact_heat_J"]["ColdDish"]
        return evidence(temp<40. and warmed>0. and all(on_rail(r,"ColdDish") for r in tail)
                and passing("dry_unload","vent","heat_balance"),final_C=temp,contact_heat_J=warmed)
    if key=="10P":
        offset=stages["shelf_1"]["offset_mm"]
        on_scale=seated("Order1","Platform1")
        return evidence(on_scale and offset>15. and passing("shelf_0","cover_0","cover_1","refrigerate"),
            error_mm=offset,on_scale=on_scale)
    raise ValueError("unknown intervention")
