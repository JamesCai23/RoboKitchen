"""Pilot material checks. Sampled physical summaries are separate from full-control replay.
Only read numerical or object-level facts, never an author's pass flag or phase index.
"""
from itertools import chain

if __package__:
    from .registry import check, read
    from .metrics import progress
    from .recipe_rules import time_ok
else:
    from registry import check, read
    from metrics import progress
    from recipe_rules import time_ok


def checks(task, prep, change, end, **evidence):
    w = {"preparation":prep, "transformation":change, "served":end}
    return dict(progress=progress(task,w), witnesses=w, evidence=evidence)


def pancake(d, s):
    contact = d["contact_s"]
    prep = (len(s["eggs"]) == 2 and all(e["wire_work_J"]>0 and e["seam_work_J"]>0 for e in s["eggs"])
            and s["mixed_fraction"]>.95 and s["whisk_travel_m"]>0 and s["wipe_work_J"]>0
            and s["pan_to_paper_J"]>0 and d["peak_tpan"]>100 and s["picked_g"]>0)
    change = (len(contact)==2 and all(time_ok("07C1","face_contact_s",x) for x in contact) and min(s["brown"])>0
              and s["gel"]>.9 and s["radius_m"]>.08 and s["vapour_g"]>0 and s["gripped_once"])
    end = (0<d["in_plate_g"]<d["issued_g"] and abs(d["issued_g"]-s["film_input_g"])<.01
           and abs(s["film_g"]-d["in_plate_g"])<.01 and s["supported_by_plate"]>.99
           and not s["gripped"] and not s["external"] and s["induction_W"]==0
           and d["release_ticks"]>=20 and d["left_g"]>0
           and abs(d["left_g"]-s["independent_bowl_scale_g"])<.1 and abs(d["mass_error_g"])<.01)
    return checks("07C1",prep,change,end,contact_s=contact,plate_g=d["in_plate_g"],left_g=d["left_g"],
                  release_ticks=d["release_ticks"])


def toast(d):
    g,service,drain=d["inlet_g"],d["service"],d["drain"]
    prep = (len(d["eggs_g"])==2 and abs(sum(d["eggs_g"])-g["egg"])<.01
            and d["whisk"]>.95 and d["trimmed_off_g"]>0 and d["crumb_g"]>0
            and sum(x>0 for x in d["seams_g"])==3 and min(d["cut_coverage"])>.99)
    both=[max(x[i] for x in d["contact_s"]) for i in [4,5]]
    change=(drain["retained_g"]>0 and min(map(max,d["face_exposure"]))>0
            and all(time_ok("03C2","face_a_s",x) for x in both) and service["towel_oil_g"]>0
            and min(max(x[i] for x in d["brown"]) for i in [4,5])>0)
    end=(len(d["final_cut"])==4 and min(d["final_cut"])>.99 and min(service["blade_work_J"])>0
         and min(service["drizzle_on_cut_g"],service["drizzle_on_top_g"])>0
         and not d["final_20_any_held"] and d["final_20_max_food_velocity_m_s"]<.05
         and abs(d["issued_minus_assigned_g"]["egg_and_milk_bath"])<.01)
    return checks("03C2",prep,change,end,eggs_g=d["eggs_g"],seams_g=d["seams_g"],face_s=both,
                  retained_g=drain["retained_g"],drizzle_g=service["drizzle_food_g"])


def soup(d):
    stages=[d[i] for i in ("soften","stew","simmer")]
    times=[s["integrated_s"] for s in stages]
    prep = (min(d["peeled"])>.99 and min(chain.from_iterable(d["dice_front"]))>.99
            and time_ok("10C1","soften_s",times[0]) and time_ok("10C1","covered_stew_s",times[1]) and stages[0]["start"]<stages[1]["start"])
    change = (time_ok("10C1","stock_cook_s",times[2]) and stages[1]["start"]<stages[2]["start"]
              and d["stirs"]>=2 and d["blade_J"]>0 and d["bay_in_blade"]==0
              and d["bay"]==["out"]*4 and d["largest_mm"]<1 and d["heat_J"]>0)
    end=(len(d["served_g"])==len(d["temperature_C"])==len(d["bread_xyz"])==len(d["turns"])==4
         and min(map(sum,d["served_g"]))>0 and min(d["temperature_C"])>50 and min(d["turns"])>=1
         and len({tuple(x) for x in d["bread_xyz"]})==4 and d["max_balance_g"]<.01)
    return checks("10C1",prep,change,end,material_s=times,stirs=d["stirs"],turns=d["turns"],
                  temperature_C=d["temperature_C"],bread=len(d["bread_xyz"]))


def potato(case):
    d=case["outcome"]
    prep=(len(case["slits"])==13 and min(case["slits"])>1 and case["min_ligament"]>0
          and d["connected"]==13 and d["oil_gaps_min_g"]>0 and d["salt_g"]>0)
    change=(time_ok("07C5","roast_s",d["roast_s"]) and d["hot_baste_at_s"] is not None
            and time_ok("07C5","baste_at_s",d["hot_baste_at_s"]) and d["scooped_g"]>0 and d["min_basted_g"]>0)
    end=(d["served"]==d["connected"]==13 and min(d["plated_mass_g"])>0 and d["common_free_ticks"]>=20
         and d["plated_basis_N"]>0 and d["gel_min"]>.9 and d["brown_min"]>0 and d["dry_min"]>0)
    return checks("07C5",prep,change,end,slits=case["slits"],connected=d["connected"],
                  roast_s=d["roast_s"],baste_s=d["hot_baste_at_s"],min_basted_g=d["min_basted_g"],
                  common_free_ticks=d["common_free_ticks"])


def cod(d):
    t=d["measured_clocks"]
    ids=[tuple(x) for cake in d["flake_ids"] for x in cake]
    prep=(time_ok("02C3","fish_simmer_s",t[0]) and time_ok("02C3","covered_stand_s",t[1]) and abs(t[2]-600)<1 and len(set(ids))==len(ids)
          and sorted(ids)==sorted(map(tuple,d["muscle"]["ids"])) and min(d["cod_g"])>0)
    cover=min(chain.from_iterable(chain.from_iterable(d["min_local_fraction"])))
    change=(len(d["cake_g"])==4 and min(d["cake_g"])>0 and cover>0 and min(d["egg_crumb_steam_g"])>0
            and all(len(pair)==2 and all(time_ok("02C3","min_fry_face_s",x) for x in pair) for pair in d["contact_s"])
            and min(chain.from_iterable(d["brown"]))>0)
    end=(d["intact"]==4 and max(d["shed_g"])<.1 and min(d["plate_s"])>0 and d["served_load_N"]["plate"]>0
         and d["reserve"]["g"]>0 and abs(d["served_mass_g"]-d["weighed_g"])<1)
    return checks("02C3",prep,change,end,min_coverage=cover,shed_g=d["shed_g"],fish_g=d["cod_g"],
                  contact_s=d["contact_s"],plate_N=d["served_load_N"]["plate"])


def shrimp(d):
    # Several control windows are present, but a final ledger alone cannot date the oil/garlic transfer.
    events=d["material"]["native"]
    s=d["physical"]["native"]
    m=d["marinade"]
    ids=[f"shrimp_{i:02d}" for i in range(1,15)]
    attached={(obj,lot):g for obj,lot,g in s["ledger_kg"]}
    sear=s["sear"]
    first, last = events["raw_board"][0],events["stable"][-1]
    release=s["release"][-20:]
    def turned(q):
        return [i+1 for i,(a,b) in enumerate(q["face_Ns"]) if min(a,b)<=0]
    miss=turned(d["physical"]["missed_turn"])
    check(len(first["cores"])==len(last["cores"])==len(s["first_pan"])==14, "shrimp count drift")
    measured={
        "raw":all(first["vein"]) and not any(first["opaque"]) and max(first["cores"])<10,
        "deveined":not any(events["rest_open"][-1]["vein"]) and s["retained_veins"]==0,
        "absorbed_sake":all(len(x)==14 and min(x)>0 for x in m["bound_sake_by_piece_g"]),
        "marinade_end":time_ok("01C3","raw_marination_s",m["observed_physics_delta_s"]) and m["controls"]>=12000 and abs(m["observed_physics_delta_s"]-m["controls"]/20)<.05,
        "flour_attached":all(attached[i,"cake_flour"]>0 for i in ids),
        "loaded":min(s["first_pan"])>events["coated"][-1]["tick"] and min(x[0] for x in s["face_Ns"])>0,
        "turned":not turned(s) and all(a<b<c for a,b,c in zip(s["first_pan"],s["flip"],s["last_pan"])),
        "seared":min(sear["core_set_min"])>.9 and len(sear["sear_s"])==14 and all(time_ok("01C3","shortest_sear_s",x) for x in sear["sear_s"]),
        "butter_parsley":all(sum(attached.get((i,lot),0) for i in ids)>0 for lot in ("parsley","salted_butter")),
        "fork_probe":any(x[1] in ids and x[2]>0 for x in s["fork"]),
        "plated":len(release)==20 and all(last["plated"]) and all(x[1]==ids and "plate" in x[2] and not x[3] for x in release)}
    return dict(progress=None, observations=measured, missing=["time-resolved garlic in oil","independent lemon identity"],
                recipe_s=m["recipe_s"], measured_s=m["observed_physics_delta_s"], wall_s=m["wall_s"],
                contrast_unturned_ids=miss,raw_g=sum(first["grams"]))


def pockets(z):
    d=z["result"]
    prep=(sorted(d["parent"])==[0,0,1,1,2,2] and min(d["notch"])>.9 and min(d["dust"])>.5
          and d["mixed"]>.9 and d["stir"]>.9 and min(d["pack"])>.9)
    a,b=d["covered_s"]
    change=(time_ok("04C3","covered_first_s",a) and time_ok("04C3","covered_second_s",b) and min(d["coat_g"])>0 and min(d["browned"])>0
            and min(d["core_C"])>65 and d["vapor_g"]>0)
    end=(len(d["in_plate"])==6 and all(d["in_plate"]) and all(d["hinge"]) and all(d["bond"])
         and min(d["retained_filling_g"])>0 and not any(d["spilled"]) and d["herb_on"]>=0 and d["speed"]<.05)
    return checks("04C3",prep,change,end,pan_s=[a,b],retained_g=d["retained_filling_g"],core_C=d["core_C"])


def mousse(d):
    m=d["milestones"]
    prep=(m["first_heat"]["absorbed_J"]>0 and m["melt"]["solid_g"]==0 and m["melt"]["stir_m"]>0
          and m["stiff"]["peak_m"]>m["soft"]["peak_m"]>0 and m["stiff"]["air_ml"]>m["soft"]["air_ml"]>0)
    g=d["glasses"]
    change=(m["folds"]["air_ml"]>m["loosen"]["air_ml"]>0 and len(g)==len(d["no_chill"])==4
            and all(time_ok("05C5","min_chill_s",x["chill_s"]) and x["core_C"]<y["core_C"] and x["structure"]>y["structure"]
                    for x,y in zip(g,d["no_chill"])))
    end=(d["release_s"]>=1 and max(d["last_second_max_speed_m_s"])<.05
         and len(g)==len(d["cream"])==len(d["shavings"])==4
         and all(x["structure"]>.9 and x["air_fraction"]>.1 and c["g"][3]>0 and f["g"][4]>0
                 for x,c,f in zip(g,d["cream"],d["shavings"])))
    return checks("05C5",prep,change,end,chill_s=[x["chill_s"] for x in g],
                  core_C=[x["core_C"] for x in g],structure=[x["structure"] for x in g])


def onion(d):
    prep=(d["melted_butter"]>.9 and d["soft"]>.9 and d["gold"]>0 and d["scrape_J"]>0
          and min(d["roux"],d["broth"])>.9)
    change=(time_ok("07C3","covered_simmer_s",d["simmer_s"]) and len(d["soup_C"])==4 and min(d["soup_C"])>40
            and len(d["shreds_per_toast"])==8 and min(d["shreds_per_toast"])>0)
    end=(sorted(d["support"])==[1,1,2,2,3,3,4,4] and min(d["buoyant_N"])>0 and not any(d["grip_N"])
         and len(d["melt_g"])==8 and min(d["melt_g"])>0 and max(d["speed"])<.05 and d["burner_W"]==0)
    return checks("07C3",prep,change,end,simmer_s=d["simmer_s"],toast_support=d["support"],
                  melted_g=d["melt_g"],soup_C=d["soup_C"],note="Require the measured covered interval for production scoring.")


def risotto(z):
    d=z["result"]
    p=d["pot"]
    prep=(min(p["onion"],p["garlic"],p["coat"])>.9 and p["soft"]>.5)
    change=(len(d["stock_draws"])>=2 and min(d["stock_draws"])>0 and d["loaded_stir_J"]>0
            and d["grate_J"]>0 and min(p["gel"],p["emulsion"])>.9)
    end=(len(d["peak_bowl_depth_m"])==2 and min(d["peak_bowl_depth_m"])>0
         and {x[1] for x in d["picks"] if x[2]>0}=={1,2} and min(d["loads"][1:3])>0
         and d["release_s"]>=1 and 0<p["core"]<1)
    return checks("09C1",prep,change,end,draws_g=d["stock_draws"],gel=p["gel"],
                  emulsion=p["emulsion"],release_s=d["release_s"],depth_m=d["peak_bowl_depth_m"])


def curry(d):
    s=d["results"]["good"]
    f=d["free"]
    prep=(len(s["raw_g"])==3 and min(s["raw_g"])>0 and min(f["cut_J"])>0
          and s["onion"]>0 and s["brown"]>0)
    change=(s["paste"]>.9 and f["stir_J"]>0 and s["reduction_g"]>0 and min(f["core_C"])>70
            and s["remaining_white_g"]<1 and f["almond_g"]>0)
    ids=[i for p in s["plates"] for i in p["meat_ids"]]
    end=(len(s["plates"])==2 and sorted(ids)==list(range(18)) and f["speed_max"]<.05
         and f["step"]-d["served"]["step"]>=20 and max(map(abs,f["stock_g"]))<.1
         and all(min(p["rice_g"],p["lime_g"],p["garnish_g"],p["chicken_g"],p["ladled_g"])>0 for p in s["plates"]))
    return checks("06C1",prep,change,end,raw_g=s["raw_g"],meat_ids=ids,reduction_g=s["reduction_g"],
                  min_core_C=min(f["core_C"]),note="No per-stage clock witness in this summary.")


CASES={"01C3","02C3","03C2","04C3","05C5","06C1","07C1","07C3","07C5","09C1","10C1"}


def evaluate(task, path):
    d=read(path/"independent.json")
    if task=="04C3":
        return pockets(d["physical"]["positive"]),{"spill":pockets(d["physical"]["spill"])}
    if task=="05C5":
        return mousse(d["simulation"]["result"]),{}
    if task=="06C1":
        return curry(d),{}
    if task=="07C3":
        return onion(d["end"]),{}
    if task=="09C1":
        return risotto(d["physics"]["recipe"]),{k:risotto(d["physics"][k]) for k in ("early","flood")}
    if task=="02C3":
        return cod(d["positive"]),{"unbound":cod(d["negative"])}
    if task=="07C5":
        return potato(d["physics"]["reference"]),{"omit":potato(d["physics"]["omit"])}
    if task=="07C1":
        return pancake(d,read(path/"result.json")),{}
    if task=="01C3":
        return shrimp(d),{}
    return {"03C2":toast,"10C1":soup}[task](d["physical"]),{}
