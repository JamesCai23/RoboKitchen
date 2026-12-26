"""Review-only operation definitions. All threshold values are observation thresholds.

Public goals have precedence. Calibration is still needed against EN scene assets.
No dependency on the trajectory generator, ground truth success, or controller IDs.
"""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path

ORDERS=json.loads(Path(__file__).with_name("orders.json").read_text(encoding="utf-8"))


def validate_catalog(get):
    """Cross-check these contracts against robokitchen.english.catalog.get."""
    mismatches={}
    for key,order in ORDERS.items():
        task=get(key)
        actual={"id":task["id"],"title":task["title"],"initial":task["initial"],
                "goal":task["instruction"],"sequence":task["procedure"],
                "equipment":", ".join(task["equipment"])}
        bad=[name for name,value in actual.items() if order[name]!=value]
        if bad:mismatches[key]=bad
    return mismatches


def limits(s):
    out={}
    for token in s.split():
        match=re.fullmatch(r"([\w.]+)(>=|<=|=)(-?[\d.]+)(?:\.\.(-?[\d.]+))?",token)
        if not match:raise ValueError(token)
        key,op,lo,hi=match.groups()
        if key in out:raise ValueError("duplicate "+key)
        if ".." in lo:lo,hi=lo.split("..")
        out[key]=[None if op=="<=" else float(lo),None if op==">=" else float(hi or lo)]
    return out

def spec(key, movers, init, chain, end, always, visual, groups="", dwell=1., capacity=None, special=""):
    # Groups define physical piece type, available origin IDs, destination volume,
    # exact or minimum count, and optional support zone at reset.
    groups=[dict(kind=k,origins=src.split("+"),zone=z,min=int(q.rstrip("+")),
                 max=None if q.endswith("+") else int(q),start=begin)
            for k,src,z,q,begin in [x.split("/")for x in groups.split()]]
    chain=[dict(stage=tag,limits=limits(cond),hold_s=span[0] if span else .1)
           for tag,cond,*span in chain]
    data=dict(id=key,order=ORDERS[key],movers=movers.split(),initial=limits(init),
              ordered=chain,final=limits(end),always=limits(always),dwell_s=dwell,
              groups=groups,calibration=capacity or {},visual=visual,special=special,
              policy_revision="en.operation.observations.v1",status="requires Isaac calibration")
    data["required_metrics"]=sorted(set().union(data["initial"],data["always"],data["final"],
                                                *(x["limits"] for x in chain)))
    data["sha256"]=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return data

S={}
def add(*a,**kw):
    k=a[0]
    assert k not in S
    S[k]=spec(*a,**kw)

add("06E","turner cloth","griddle_count=6 blade_oil_g>=0 rest_oil_g>=0.1",
    [("edge_under","edge_under_mm>=10"),("loaded_lift","blade_load_N>=0.04"),
     ("served","plate_a_count=3 plate_b_count=3"),
     ("scrape","crumbs_collected_g>=0.01"),("clean","wipe_N>=0.05")],
    "griddle_count=0 plate_a_count=3 plate_b_count=3 blade_oil_g<=0.01 rest_oil_g<=0.01 rest_gap_mm<=2 rest_tilt_deg<=8",
    "griddle_tilt_deg<=8 hand_food_N<=0.02 largest_tear_mm<=2",
    "A shallow side view must resolve the thin tapered blade under each flexible corn tortilla. Inspect the riveted neck, slots, underside contact, both three-piece stacks and clean rest.",
    "tortilla/griddle/plate_a/3/griddle tortilla/griddle/plate_b/3/griddle",
    special="Every piece needs turner contact while lifted clear. Its support path may include another tortilla on the same plate. No direct hand transport.")

add("09E","ladle cloth","pot_ml>=150 ladle_ml=0 a_ml=0 b_ml=0 c_ml=0 spill_ml=0",
    [("stir","stir_path_mm>=50"),("dip","ladle_ml>=5"),
     ("served","a_ml>=20 b_ml>=20 c_ml>=20"),("wash","wash_ml>=10")],
    "ladle_ml<=1 ladle_soil_g<=0.01 counter_ml<=1 rest_gap_mm<=2 a_ml>=20 b_ml>=20 c_ml>=20",
    "pot_tilt_deg<=8 hand_food_N<=0.02",
    "Resolve the ladle cavity, liquid meniscus, handle joint and changing loads. Show solids and liquid levels in all three bowls together, then the washed ladle on its rest.",
    " ".join(f"{kind}/pot/bowl_{b}/4/pot" for b in "abc" for kind in ("potato","carrot")),
    special="For every vegetable require support by the raised ladle before deposit. Track broth volume and the per-bowl flows while tipping. Maximum final pairwise volume difference is 10 mL.")

add("06M","heavy light","heavy_C=10..40 light_C=25..75 heavy_W=0 light_W=0 heavy_ml>=50 light_ml>=50",
    [("heat","heavy_W>=20",.5),("energy","heavy_J>=100 light_J>=20")],
    "heavy_C=77..83 light_C=49..55 heavy_W=0 light_W=0 heavy_gap_mm<=2 light_gap_mm<=2 heavy_offset_mm<=20 light_offset_mm<=20",
    "heavy_ml>=45 light_ml>=45", "Read both thermometers, burner state and pan-to-trivet clearance simultaneously. Show the different wall thickness and residual heat.",
    dwell=5.,special="Both temperatures must stay in band for five seconds with power off and both trivets loaded.")

add("07M","wrong replacement displaced",
    "wrong_on_zone=1 other_offset_mm>=30 a_W=0 b_W=0",
    [("test","a_dial>=0.03 b_dial>=0.03 a_W<=5 b_W<=5"),
     ("isolate","a_dial<=0.01 b_dial<=0.01"),
     ("seat","a_offset_mm<=15 b_offset_mm<=15 wrong_rack_gap_mm<=2"),
     ("power","a_W>=20 b_W>=20 a_offset_mm<=15 b_offset_mm<=15",1.)],
    "a_dial<=0.01 b_dial<=0.01 a_W=0 b_W=0 a_J>=20 b_J>=20 wrong_rack_gap_mm<=2 a_offset_mm<=15 b_offset_mm<=15",
    "live_move_mm<=2 min_water_ml>=30",
    "Show the offset coil rings, ferromagnetic bases, rack support and power indicators changing when the pan material and centring change.")


def pair(pattern):
    return " ".join(pattern.format(i=i) for i in "ab")

add("01P","knife tub_a tub_b",
    "stock_count=2 joined_cuts>=18 wash_ml=0",
    [("wash","wash_ml>=150"),("trim","trim_g>=2"),("portion","joined_cuts=0 cut_N>=0.1"),
     ("weigh","tare_a_g>=10 tare_b_g>=10 lid_on_scale_g<=1 net_a_g>=40 net_b_g>=30")],
    "joined_cuts=0 min_round_mm>=3 max_round_mm<=16 min_baton_length_mm>=40 max_baton_width_mm<=15 scraps_on_scale_g<=0.5 waste_captured_pct>=98 knife_residue_g<=0.02 block_depth_mm>=45",
    "balance_error_g<=2 scale_error_g<=2",
    "Show dark skin, pale flesh, intact rind rings, straight baton ends, both open tubs on the scale and the knife inside its block.",
    "round/courgette1+courgette2/tub_a/12+/- baton/courgette1+courgette2/tub_b/8+/-")

add("01M","strainer colander",
    "inflow_ml_s>=20 debris_g>=1 initial_drain_ml_s<=15",
    [("stop","inflow_ml_s=0"),("rescue","sink_mushrooms=0 colander_count=8"),
     ("clear","basket_lift_mm>=25 waste_g>=1"),("test","basket_gap_mm<=2 inflow_ml_s>=30 drain_ml_s>=25",1.)],
    "inflow_ml_s=0 basket_gap_mm<=2 sink_depth_mm<=3 debris_g<=0.1 colander_pool_ml<=2",
    "overflow_ml<=1 lost_scraps_g<=0.2",
    "Resolve eight mushroom caps and stems, perforated strainer in its seat, waterline relative to rim and debris inside the waste cup.",
    "button_mushroom/sink/colander/8/sink")

add("01E","bag loaf tomato_bowl fridge_door",
    "bag_opening_mm>=80 bag_load_g>=500",
    [("support","rim_support_N>=0.2 bag_load_g>=500"),("unload","bag_load_g<=5"),
     ("close","door_deg<=2 gasket_gap_mm<=2"),("fold","fold_height_mm<=45")],
    "bag_load_g<=5 door_deg<=2 gasket_gap_mm<=2 fold_height_mm<=45 counter_load_g<=5 bowl_tilt_deg<=8",
    "egg_fractures=0 loaf_compression_pct<=15 unsupported_extractions=0",
    "Show the bag handles bearing tension, shell contact with individual sockets, bread spring-back and separate storage spaces.",
    " ".join(f"egg/bag/socket_{i}/1/bag" for i in range(6))+" tomato/bag/tomato_bowl/4/bag loaf/bag/bread_bin/1/bag bag_fabric/bag/bag_slot/1/-")

add("02P","jug insert_a insert_b lid_a lid_b","water_a_ml=0 water_b_ml=0 jug_ml>=725",
    [("measure","pour_ml_s>=10"),("fill","water_a_ml=290..310 water_b_ml=415..435"),
     ("assemble",pair("insert_{i}_gap_mm<=2 lid_{i}_gap_mm<=2"))],
    "water_a_ml=290..310 water_b_ml=415..435 jug_ml<=3 jug_slot_mm<=5 "+pair("insert_{i}_gap_mm<=2 lid_{i}_gap_mm<=2 lid_{i}_tilt_deg<=3 water_gap_{i}_mm>=8 match_error_{i}_mm<=2"),
    "spill_ml<=3 balance_error_ml<=3",
    "Show engraved unequal fill lines, air gaps under both perforated baskets and circumferential lid seating. Inspect jug return.",
    capacity={"target_ml":[300,425]})

add("02M","jug funnel screen brush","jug_residue_g>=0.2 screen_pulp_g>=0.5 rack_load_N>=0.1",
    [("remove","screen_gap_mm>=25"),("brush","brush_N>=0.1 waste_g>=0.4"),
     ("rinse","rinse_ml>=120"),("flow","screen_gap_mm<=1 test_in_ml_s>=25 test_out_ml_s>=23",1.)],
    "screen_gap_mm<=1 screen_pulp_g<=0.02 jug_residue_g<=0.02 residual_ml<=2 jug_slot_mm<=5 funnel_slot_mm<=5 slot_spacing_mm>=35",
    "existing_shift_mm<=4 escaped_pulp_g<=0.1",
    "Show screen holes against backlight before and after brushing, fitted retainer, flow below the outlet and three distinct occupied slots.")

add("02E","peeler knife","stock_g=270..330 carrot_count=2 joined_cuts>=26",
    [("peel","peel_g>=3 peeler_N>=0.05"),("portion","knife_N>=0.1 joined_cuts=0"),
     ("load","lower_count=12 upper_count=16")],
    "lower_count=12 upper_count=16 joined_cuts=0 peel_on_food_g<=0.2 min_round_mm>=6 max_round_mm<=15 min_baton_length_mm>=35 max_baton_width_mm<=8 offcuts_missing_g<=1 scrap_capture_pct>=98",
    "balance_error_g<=2",
    "Show tapered roots with a lighter vascular core, distinct peeled ribbons in the scrap bowl, 12 thick rounds and 16 slender batons on separate perforated trays.",
    "round/carrot1+carrot2/lower/12/- baton/carrot1+carrot2/upper/16/-")

add("03P","basket spinner_lid outer_bowl","heads=2 grit_g>=0.1",
    [("wash","rinse_ml>=300"),("first","a_in_basket>=8 rpm>=150 lid_gap_mm<=2",2.),
     ("drain","outer_pool_ml<=5 rpm<=10 drained_ml>=10"),("second","b_in_basket>=8 rpm>=150 lid_gap_mm<=2",2.)],
    "grit_g<=0.01 basket_count=0 rpm<=5 "+pair("box_{i}_pool_ml<=1"),
    "torn_g<=2",
    "Inspect ruffled leaf bases, separated lots, mesh basket coupling and water collected outside the rotating basket.",
    pair("leaf/head_{i}/box_{i}/8+/-"))

add("03M","rack filter ladle bowl_a bowl_b","filter_scraps_g>=1 arm_clearance_mm<=0 nested_depth_mm>=10",
    [("withdraw","rack_extension_mm>=150"),("clean","filter_lift_mm>=20 filter_rinse_ml>=80 waste_g>=0.9"),
     ("reseat","lock_depth_mm>=3 nested_depth_mm<=1 arm_clearance_mm>=5"),
     ("test","arm_travel_deg>=330 door_deg<=2")],
    "filter_scraps_g<=0.05 lock_depth_mm>=3 nested_depth_mm<=1 arm_clearance_mm>=5 min_exposure_pct>=65 door_deg<=2 latch_depth_mm>=2 spray_ml_s>=30",
    "unlatched_flow_ml<=1",
    "Show filter bayonet and locking mark, bowl openings exposed to jets, ladle clear of the full swept disc and latch compression.")


add("03E","scoop knife tray_a tray_b","stock_g=570..630 seeds_g>=8 stem_g>=1 joined_cuts>=11",
    [("scoop","scoop_N>=0.1 cavity_waste_g>=8"),("trim","stem_g<=0.1"),
     ("portion","joined_cuts=0 knife_N>=0.1"),("weigh","net_a_g>=120 net_b_g>=120")],
    "seeds_g<=0.1 stem_g<=0.1 joined_cuts=0 skinless_count=0 scrap_capture_pct>=98",
    "balance_error_g<=3 scale_error_g<=2",
    "Show the stringy cavity and seeds leaving the squash, exposed flesh, curved green rind on each of twelve wedges, tared scale and separate waste.",
    pair("wedge/squash/tray_{i}/6/-"),special="Compare delivered edible masses using the lighter tray as denominator. Maximum imbalance is 10 percent.")

add("04P","pack_a pack_b sample_a sample_b","pack_count=2 "+pair("pack_{i}_g>=120"),
    [("tare",pair("tare_{i}_g>=10")),("portion","mat_load_N>=0.5 "+pair("net_{i}_g=75..85")),
     ("seal",pair("sample_seam_{i}_mm<=1 pack_seam_{i}_mm<=1")),("clean","wipe_N>=0.05")],
    "soil_g<=0.02 "+pair("net_{i}_g=75..85 sample_seam_{i}_mm<=1 pack_seam_{i}_mm<=1 label_error_{i}_mm<=4 shelf_offset_{i}_mm<=15 remainder_{i}_g>=25"),
    "cross_lot_g<=0.05 balance_error_g<=2 scale_error_g<=1",
    "Lot IDs on packs, labels and boxes must be readable together. Inspect separate tared masses, poultry texture, opposing seal edges and washed mat.",
    pair("poultry/pack_{i}/sample_{i}/1+/-"))

add("04M","pot plate_a plate_b plate_c scraper","liquid_ml>=100 dirty_plates=3",
    [("decant","receiver_ml>=95 pot_tilt_deg>=30"),("scrape","scraper_N>=0.1 caddy_g>=1"),
     ("load","rack_items=4 handle_clearance_mm>=5")],
    "rack_items=4 min_spacing_mm>=4 spray_gap_mm>=6 handle_clearance_mm>=5 liquid_ml<=3 residue_g<=0.2 lost_liquid_ml<=3",
    "drain_solids_g<=0.1 balance_error_ml<=3",
    "Follow the pour into the receiver. Inspect folded rack tines, plate separation, caddy scraps and handle clearance with the door moving.",
    "plate/dish1+dish2+dish3/lower_rack/3/- pot/stockpot/lower_rack/1/-")

add("04E","knife pepper_red pepper_yellow","whole_count=2 attached_cores=2 seed_count>=12",
    [("open","opened_lobes>=2 knife_N>=0.1"),("clean","attached_cores=0 attached_ribs_g<=0.1"),
     ("slice","joined_cuts=0 strip_count>=16")],
    "joined_cuts=0 food_seeds=0 core_on_food_g<=0.1 min_curvature_deg>=10 max_wall_mm<=10 scrap_capture_pct>=98",
    "balance_error_g<=2",
    "Inspect lobed shoulders, green peduncles, hollow chambers, white ribs and seeds. Strips need glossy curved outer skin and matte lighter cut edges on both platters.",
    pair("red_strip/red/plate_{i}_red/1+/- yellow_strip/yellow/plate_{i}_yellow/1+/-"),
    special="Each platter contains both colours equally. Require at least eight pieces of each colour across both platters.")

add("05P","corer knife apple_spare pear_spare lid_a lid_b","whole_count=4",
    [("select","selected_ripe_count=2"),("core","extracted_cores=2 corer_N>=0.1"),
     ("portion","joined_cuts=0 knife_N>=0.1 wedge_count=16")],
    "core_on_food_g<=0.05 joined_cuts=0 spare_cuts=0 "+pair("lid_{i}_gap_mm<=1 lid_{i}_clips>=2"),
    "balance_error_g<=2",
    "Show visible ripeness differences, removed seed columns, skin and pale flesh, four wedges per compartment and both uncut spares inside the drawer.",
    pair("apple_wedge/ripe_apple/box_{i}_apple/4/- pear_wedge/ripe_pear/box_{i}_pear/4/-")+" apple_unripe/other_apple/drawer/1/- pear_unripe/other_pear/drawer/1/-")

add("05M","glass_a glass_b rack_low rack_high","glasses_dirty=2 bowls_unloaded=4 plates_unloaded=2",
    [("wash","min_glass_rinse_ml>=75 max_glass_soil_g<=0.02"),("invert","min_glass_tilt_deg>=160"),
     ("load","upper_items=4 lower_items=2 arm_clearance_mm>=6"),("wash_cycle","cycle_angle_error_deg<=3 machine_flow_ml_s>=25")],
    "min_glass_tilt_deg>=160 max_glass_soil_g<=0.02 puddle_ml<=2 upper_items=4 lower_items=2 arm_clearance_mm>=6 door_deg<=2 machine_flow_ml_s>=25 cycle_angle_error_deg<=3",
    "glass_in_machine=0 fractured_rims=0",
    "Require transparent thin glass rims on the padded mat, distinct metal plates below, exposed upper bowls and a legible programme mark.",
    "glass/glass1+glass2/mat/2/- bowl/b1+b2+b3+b4/upper/4/- plate/p1+p2/lower/2/-")

add("05E","knife salt_shaker sheet","whole_count=2 liquid_ml=0",
    [("slice","round_count>=16 joined_cuts=0 knife_N>=0.1"),("salt","min_salt_g>=0.03 max_salt_g<=0.6"),
     ("drain","sieve_clearance_mm>=10 liquid_ml>=3"),("blot","sheet_gain_g>=1 blot_N>=0.1")],
    "liquid_ml>=3 joined_cuts=0 sheet_saturation_pct<=95 surface_water_g<=2 max_overlap_pct<=5 thickness_spread_mm<=3 scrap_capture_pct>=98",
    "balance_error_g<=3",
    "Show purple epidermis, speckled seed pattern in moist flesh, raised sieve, drops in the bowl, darkened blotting sheet and two unstacked plates.",
    pair("round/aubergine1+aubergine2/plate_{i}/1+/-"),
    special="Require at least 16 pieces total. During the final hold each piece must touch its own plate directly.")

add("06P","bowl_a bowl_b tray knife","heads=2 cucumber_count=2",
    [("portion","floret_count>=18 coin_count>=18 joined_cuts=0"),
     ("balance","bowls_on_tray=2 com_margin_mm>=15"),("carry","tray_lift_mm>=30 bowls_on_tray=2",.4)],
    "bay_a_offset_mm<=15 bay_b_offset_mm<=15 joined_cuts=0",
    "existing_shift_mm<=5 tray_tilt_deg<=10 spilled_pieces=0",
    "Inspect branched florets and translucent seed-centred coins at both passes. Keep the prior load and labelled rear bays in frame.",
    pair("floret/head1+head2/bowl_{i}/6+/- coin/cucumber1+cucumber2/bowl_{i}/6+/-"),
    special="A requires 2 florets per coin. B requires 2 coins per floret.")


add("07P","peeler knife","spears=8 carrot_count=2 woody_ends=8",
    [("wash","min_rinse_ml>=15"),("trim","woody_ends=0 peel_g>=2"),
     ("size","joined_cuts=0 baton_count=16")],
    "woody_ends=0 max_length_error_mm<=10 grit_g<=0.02 joined_cuts=0 scrap_capture_pct>=98 "+pair("pool_{i}_ml<=1"),
    "balance_error_g<=2",
    "Show intact spear tips, woody fibrous ends in the scrap dish, carrot peel curls and cut lengths aligned across both draining baskets.",
    pair("spear/bunch/basket_{i}/4/- long_baton/carrot1+carrot2/basket_{i}/8/-"))

add("07E","leaker good_carton shelf egg_tray cloth","shelf_milk_ml>=5 leak_ml_s>=0.1",
    [("isolate","leaker_tray_margin_mm>=4"),("stage","temporary_eggs=6 temporary_cartons=1"),
     ("remove","shelf_extension_mm>=150 spill_captured_ml>=4"),("wash","rinse_ml>=150 shelf_milk_ml<=0.1"),
     ("install","rail_left_mm>=20 rail_right_mm>=20 shelf_water_ml<=1")],
    "rail_left_mm>=20 rail_right_mm>=20 shelf_milk_ml<=0.1 shelf_water_ml<=1 shelf_cartons=1 shelf_eggs=6 door_deg<=2 gasket_gap_mm<=2 rebound_deg<=2",
    "egg_milk_ml<=0.05 egg_cracks=0 escaped_milk_ml<=1",
    "Show leaking seam and drip tray, six shells in their carrier, removable shelf edges engaged on both rails, dry finish and compressed gasket.",
    "egg/tray/egg_tray/6/egg_tray milk_carton/intact/shelf/1/shelf milk_carton/leaking/spill_tray/1/shelf")

add("08P","dirty_basket clean_basket knife lid_a lid_b","cucumbers=2 tomatoes=12 soil_g>=0.5",
    [("prewash","dirty_rinse_ml>=250"),("swap","clean_basket_stock_g>=150"),
     ("rinse","clean_rinse_ml>=200 soil_g<=0.01 drain_ml>=50"),
     ("cut","joined_cuts=0 halved_tomatoes=12 knife_N>=0.1")],
    "joined_cuts=0 soil_g<=0.01 trapped_count=0 "+pair("lid_{i}_gap_mm<=1 lid_{i}_clips>=2 box_{i}_pool_ml<=1"),
    "dirty_basket_in_clean_s=0 unwashed_cuts=0 dirty_tool_cuts=0 balance_error_g<=2",
    "Use colour-coded baskets, visible soil in the prewash, wet cucumber rind and tomato seed chambers. Inspect the full seal line on each box.",
    pair("round/cucumber1+cucumber2/box_{i}/8+/- tomato_half/tomatoes/box_{i}/12/-"))

add("08M","jug cup cloth","pot_a_ml=130..160 pot_b_ml=205..235 transfer_a_ml=0 transfer_b_ml=0",
    [("measure","jug_ml>=100 cup_ml>=40"),("carry","jug_travel_mm>=200 cup_travel_mm>=200"),
     ("transfer","transfer_a_ml>=130 transfer_b_ml>=180"),("wipe","wipe_N>=0.05")],
    "pot_a_ml=290..310 pot_b_ml=415..435 tap_a_ml_s=0 tap_b_ml_s=0 jug_slot_mm<=8 cup_slot_mm<=8 route_water_ml<=1 jug_ml<=2 cup_ml<=2",
    "balance_error_ml<=3 discarded_ml<=2",
    "Show legible graduations and menisci in the starting pots, two unequal measures, separate pours and the dry route back to the island.",
    capacity={"target_ml":[300,425]},special="Integrate both fill and pour flows. Reject corrections made by draining a pot.")

add("08E","board_a board_b dirty_brush dishes",
    "dirty_flow_ml_s>=10 clean_flow_ml_s>=10 min_board_oil_g>=0.5",
    [("stop","dirty_flow_ml_s=0 clean_flow_ml_s=0"),("protect","dish_dry_clearance_mm>=10"),
     ("scrub","min_brush_work_J>=0.02 max_board_oil_g<=0.03"),("rinse","min_clean_rinse_ml>=100")],
    "dirty_flow_ml_s=0 clean_flow_ml_s=0 max_board_oil_g<=0.03 groove_oil_g<=0.01 board_spacing_mm>=15 min_board_tilt_deg>=65 rack_contacts>=2 dishes_water_ml<=0.2",
    "dirty_brush_dish_N<=0.01 greasy_crossings=0",
    "Resolve board grooves, oil sheen, brush colour marks and draining faces of both boards. Frame the clean tableware clear of splash.")

add("09P","box_a box_b box_c lid_a lid_b lid_c",
    "rice_g>=270 florets>=12 min_tare_difference_g>=5",
    [("tare","min_tare_g>=10 tared_boxes=3"),
     ("pack","net_a_g=115..125 net_b_g=145..155 net_c_g=175..185"),
     ("seal","max_lid_gap_mm<=1 max_ticket_offset_mm<=3"),
     ("carry","min_path_mm>=250 min_height_gain_mm>=100")],
    "net_a_g=115..125 net_b_g=145..155 net_c_g=175..185 min_rice_g>=40 max_lid_gap_mm<=1 max_ticket_offset_mm<=3 max_bay_error_mm<=10",
    "scale_error_g<=1 balance_error_g<=2 pillar_penetration_mm<=1",
    "Show grains, floret heads, individual scale readings, distinct closures, numbered tickets and the pillar beside all high bays.",
    " ".join("floret/broccoli/box_{0}/4+/- rice_portion/rice/box_{0}/1+/-".format(i) for i in "abc"))

add("09M","rack tray_a tray_b grips","rack_C=10..35 air_C=10..35 left_rail_mm<=5 trays_inside=0",
    [("seat","rack_C<=40 left_rail_mm>=20 right_rail_mm>=20"),
     ("preheat","air_C=175..185 rack_C=160..185 trays_inside=0 heater_W>=10",.5),
     ("first","trays_inside=1 grip_N>=1"),("second","trays_inside=2 grip_N>=1"),
     ("recover","air_C=175..185 rack_C=160..185 door_deg<=2",1.)],
    "trays_inside=2 door_deg<=2 heater_W=0 tray_spacing_mm>=30 max_tilt_deg<=5 gasket_gap_mm<=2 left_rail_mm>=20 right_rail_mm>=20",
    "unprotected_hot_N<=0.01",
    "Inspect telescoping rail detents, two thermometer readings, both insulated grips, cavity clearance and the power indicator after recovery.",
    "tray/tray1+tray2/level_a/1/- tray/tray1+tray2/level_b/1/-",
    capacity={"air_band_C":[175,185],"rack_band_C":[160,185]})

add("10P","box_a box_b corer knife fridge_door","pears=2 cucumbers=2 min_tare_difference_g>=5",
    [("retrieve","retrieved_count=4 door_deg<=2"),("tare",pair("tare_{i}_g>=10")),
     ("wash","pear_rinse_ml>=100 cucumber_rinse_ml>=100"),("portion","removed_cores=2 joined_cuts=0"),
     ("weigh",pair("net_{i}_g>=80"))],
    "removed_cores=2 core_on_food_g<=0.1 door_deg<=2 joined_cuts=0 "+pair("lid_{i}_gap_mm<=1 shelf_offset_{i}_mm<=15 net_{i}_g>=80"),
    "mixed_wash_g<=0.1 scale_error_g<=1 balance_error_g<=2",
    "Require visible compartment dividers, cored pear profile, clear cucumber seeds, both tare readings, closed lids and the marked cold shelf.",
    pair("round/cucumber1+cucumber2/box_{i}_cucumber/8/- pear_wedge/pear1+pear2/box_{i}_pear/6/-"))

add("10M","damp_pad hot_tray service_tray grips","meal_C>=65 tray_C=10..30 humidity_pct>=65 rack_C>=80 damp_g>=2",
    [("clear","damp_pad_offset_mm>=75"),("unload","grip_N>=1 hot_gap_mm<=2"),
     ("vent","door_deg=10..60 humidity_pct<=50 rack_C>=55",.5),
     ("warm","tray_C>=40 rack_clearance_mm<=2")],
    "hot_gap_mm<=2 service_gap_mm<=2 dry_pad_g<=0.5 max_tray_tilt_deg<=5 tray_C>=40 humidity_pct<=55",
    "heater_W=0 hot_damp_N<=0.01 unprotected_hot_N<=0.01",
    "Observe thermometer and humidity together, vent opening, grip compression, visibly damp pad set aside and both trays resting level.",
    "tray/meal/dry_pad/1/rack tray/serving/service_spot/1/-")

add("10E","old_stock milk_a milk_b cabbage crate fridge_door",
    "door_deg=65..115 aisle_blocked_mm>=200 crate_load_g>=800 milk_in_crate=2 cabbage_in_crate=1",
    [("rotate","old_stock_advance_mm>=40"),("load","milk_in_crate=0 cabbage_in_crate=0 date_depth_mm>=20"),
     ("close","gasket_gap_mm<=2 door_deg<=2"),("retreat","base_clearance_mm>=50 crate_bay_error_mm<=15")],
    "door_deg<=2 gasket_gap_mm<=2 aisle_blocked_mm=0 crate_load_g<=1 base_clearance_mm>=50 crate_bay_error_mm<=15 date_depth_mm>=20 min_carton_upright_deg>=85",
    "leaf_compression_pct<=15 gasket_trapped_g<=0.1",
    "Frame the projecting door and obstructed aisle at reset, readable carton dates, pale leaf ribs, shelf depths, clear gasket, crate bay and the entire robot footprint.",
    "milk_carton/new1+new2/dairy_shelf/2/crate napa_cabbage/head/produce_shelf/1/crate milk_carton/old/dairy_shelf/1/dairy_shelf")

assert set(S)==set(ORDERS) and len(S)==30


# Private physical limits. SI units except where the field names declare otherwise.
# Bind these values to each exported contract, including observations outside metrics.
from copy import deepcopy
GLOBAL={
    "sample_hz":[10,20], "clock_tolerance_s":0.0005,
    "motion_min_m":0.015, "speed_max_m_s":3., "settled_excursion_max_m":0.006,
    "zone_tolerance_m":0.0015, "contact_min_Ns":0.000001,
    "force_peak_max_N":120., "force_min_N":0.01, "support_window_s":0.2,
    "required_trace":["time_s","q","xyz_m","contacts_Ns","held","drive_N","metrics"],
    "required_reset":["pieces","zones"], "piece_fields":["kind","source","mass_g","dims_m"]
}
# Groups describe physical inventory. Split pieces are identified by persistent
# material cells, cut from their parent geometry, and tracked from reset onward.
RULES={
    "01P":{"compare_g":{"tub_a":"net_a_g","tub_b":"net_b_g"}},
    "02E":{"shape_mm":{"round":[[6,15],[12,55],[12,55]],"baton":[[2,8],[3,8],[35,125]]},
           "stock_g":"stock_g","min_yield":.60},
    "03E":{"compare_g":{"tray_a":"net_a_g","tray_b":"net_b_g"},
           "stock_g":"stock_g","min_yield":.50,"max_ratio":1.1},
    "04P":{"compare_g":{"sample_a":"net_a_g","sample_b":"net_b_g"}},
    "04E":{"min_per_colour":8,"shape_mm":{"red_strip":[[2,10],[4,30],[25,110]],
                                      "yellow_strip":[[2,10],[4,30],[25,110]]}},
    "05E":{"min_batch":16,"direct":True,"shape_mm":{"round":[[3,17],[20,110],[20,110]]}},
    "06P":{"ratios":{"bowl_a":[2,1],"bowl_b":[1,2]}},
    "06E":{"carrier":"turner","lift_m":.02,"shape_mm":{"tortilla":[[1,6],[75,225],[75,225]]}},
    "09E":{"carrier":"ladle","lift_m":.02,"max_spread_ml":10.,"max_flow_error_ml":2.,
           "shape_mm":{"potato":[[7,35]]*3,"carrot":[[7,35]]*3}},
    "09P":{"compare_g":{"box_"+i:"net_"+i+"_g" for i in "abc"}},
    "10P":{"compare_g":{"box_"+i+"_"+k:"net_"+i+"_g" for i in "ab" for k in ("cucumber","pear")}},
}
for key,c in S.items():
    c["rules"]=RULES.get(key,{})
    c["trace"]=GLOBAL
    if key=="09E":
        c["required_metrics"]+=["ladle_pitch_deg"]
    del c["sha256"]
    c["sha256"]=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def contract(key):
    """Return a detached copy of the public order and observation checks."""
    return deepcopy(S[key])
