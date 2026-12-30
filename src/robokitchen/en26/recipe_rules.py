"""Pilot instrument requirements for each written recipe. Keep these on the host.

A plain scalar is a strictly positive measured quantity. Thresholds describe
physical units, contact durations and observable counts. The host accumulates
contact time only during the stated physical conditions. Group membership
determines Progress. It does not impose a serial execution order.
"""


def eq(field, value):
    return (field,value,value)


def at_least(field, value):
    return (field,value,None)


def around(field, value):
    if field.endswith("_s") and field != "potato_toss_at_s":
        return field, value * 85 / 100, value * 115 / 100
    return field, value * .90, value * 1.10


def interval(field, low, high):
    """Range in the written recipe. Do not apply to single minima or event exceptions."""
    assert field.endswith("_s") and not field.endswith("_at_s")
    return field, low * 9 / 10, high * 11 / 10


def g(phrase, *limits):
    return phrase, tuple((x,None,None) if isinstance(x,str) else x for x in limits)


RULES = {
"01C1": (
    g("Lightly whisk",eq("opened_eggs",2),"whisk_work_J",around("preheat_s",60),"melted_butter_g",eq("browned_butter_g",0)),
    g("lifting and folding",at_least("undisturbed_first_s",20),at_least("undisturbed_second_s",10),at_least("fold_contacts",2),"off_heat_set_g"),
    g("final stir","last_stir_J","soft_curd_g",eq("scorched_g",0),"plated_toast_g")),
"01C2": (
    g("Dry fry",around("toasted_spices_s",60),"cooled_spices_g","processor_work_J","scraped_paste_g","jarred_excess_g"),
    g("Add the chicken","separated_oil_g",interval("paste_fry_s",60,120),"coated_chicken_g",around("simmer_s",600),"cooked_core_g"),
    g("spoon some rice",eq("rice_with_curry",4),"coriander_on_rice_g","chilli_on_rice_g","spring_onion_on_rice_g","lime_wedge_g")),
"01C3": (
    g("Remove veins",eq("veins_removed",14),"minced_garlic_g",eq("garlic_germs_left",0),"starch_rub_g","salt_rub_g","rinse_ml","paper_gain_g"),
    g("Mix with sake",eq("marinating_raw",14),"sake_g","marinade_salt_g","pepper_g",eq("floured_in_marinade",0)),
    g("Rest 10 min",at_least("raw_marination_s",600),"drained_liquid_g"),
    g("coat lightly in flour",eq("drained_floured",14),"min_flour_g"),
    g("Warm garlic","low_heat_garlic_oil_J","garlic_in_oil_g"),
    g("in a single layer",eq("distinct_pan_contacts",14),eq("stacked_shrimp",0)),
    g("turn them",eq("turned_shrimp",14),"min_reverse_contact_s"),
    g("1–2 min sear",interval("shortest_sear_s",60,120),interval("longest_sear_s",60,120),eq("opaque_centres",14),"min_browned_area_mm2"),
    g("Toss with butter","toss_work_J","melted_butter_on_shrimp_g","parsley_on_shrimp_g"),
    g("on the fork","fork_lift_N","curl_change_rad",eq("intact_fans",14),"lemon_on_plate_g")),
"01C4": (
    g("Peel the rims",around("round_thickness_mm",10),"removed_rim_g","collected_peel_g",eq("broken_cores",0)),
    g("simmer covered","boil_vapour_g",around("covered_simmer_s",600),"uncovered_evaporation_g","stir_work_J"),
    g("lift a round","glazed_carrot_g","min_glaze_g","garnish_g","lift_N")),
"01C5": (
    g("shape into four","drained_ml","paper_gain_g","blend_work_J",eq("formed_patties",4)),
    g("on each side",at_least("min_face_fry_s",180),"min_golden_area_mm2","toasted_pitta_g"),
    g("Serve with","salsa_g","plated_salad_g","plated_cucumber_g","plated_olives_g","plated_hummus_g")),
"02C1": (
    g("brown 2 chopped",eq("cut_breasts",2),interval("chicken_fry_s",300,480),"browned_chicken_g","chicken_reserved_g"),
    g("Cover and simmer",interval("onion_fry_s",180,240),at_least("chorizo_fry_s",300),"chicken_returned_g",at_least("covered_rice_s",1200)),
    g("verify tenderness","tender_rice_g",eq("hard_rice_g",0),"served_chicken_g")),
"02C2": (
    g("Strain","crushed_garlic_g",at_least("covered_broth_s",300),"sieved_stock_g","discarded_solids_g"),
    g("Fry","cornflour_on_tofu_g","min_tofu_face_brown_g","noodle_drain_ml",interval("green_reheat_s",60,120)),
    g("Divide the noodles",eq("bowls_with_broth_and_noodles",2),"intact_tofu_g","plated_greens_g","plated_toppings_g")),
"02C3": (
    g("flake it",at_least("fish_simmer_s",240),at_least("covered_stand_s",600),"drained_potato_g","fork_mash_J","flake_g","sauce_mixed_g"),
    g("shape into four",eq("formed_cakes",4),"min_egg_film_g","min_crumb_g","test_crumb_brown_g",around("min_fry_face_s",300),around("max_fry_face_s",300),"min_crust_g"),
    g("reserved sauce","sauce_on_plate_g","lemon_on_plate_g","watercress_on_plate_g",eq("cakes_with_cod",4))),
"02C4": (
    g("Trim the cluster",around("half_round_mm",10),"trimmed_stem_g","minced_garlic_g","browned_mince_g","soft_mushroom_g","coated_courgette_g"),
    g("Snap spaghetti","snapped_pasta_g","boiling_liquid_g",at_least("covered_pasta_s",540),at_least("stir_contacts",2),"uncovered_reduction_g",eq("pasta_drained_g",0)),
    g("sauced forkful","cheese_on_pasta_g","parsley_on_pasta_g","fork_load_N","absorbed_liquid_g")),
"02C5": (
    g("whisk","water_bath_heat_J","melted_butter_g","beaten_egg_g","whisk_work_J"),
    g("until thickened",around("heated_whisk_s",600),"viscosity_gain_mPa_sec","sieved_curd_g","removed_zest_g"),
    g("Weigh","jar_net_g","toast_sample_net_g","toast_curd_g")),
"03C1": (
    g("eight pieces",around("onion_mm",7),"blot_gain_g",eq("fresh_tofu_pieces",8)),
    g("skim foam","browned_beef_g","skimmed_foam_g","beef_moved_mm",around("covered_simmer_s",480)),
    g("Serve beef","separate_beef_g","soft_onion_g","broth_in_dish_g")),
"03C2": (
    g("four thin layers",eq("cut_slices",4),"trimmed_crust_g",eq("jam_seams",2),eq("nut_seams",1),"press_N",eq("whisked_eggs",2)),
    g("Dip all faces",eq("wet_faces",6),"bath_retained_g","bath_left_g","drip_g",interval("face_a_s",180,240),interval("face_b_s",180,240),"min_face_brown_g"),
    g("cut through all layers","paper_oil_g","drizzle_g",eq("cut_layers",4),"blade_work_J")),
"03C3": (
    g("soften",at_least("aromatics_s",300),interval("tomato_bubble_s",480,600),"sauce_reduction_g"),
    g("make 4 dips",eq("dips",4),eq("eggs_into_dips",4),interval("covered_egg_s",360,480),"egg_set_g"),
    g("crusty bread","served_bread_g","coriander_on_eggs_g")),
"03C4": (
    g("four raw",eq("raw_loaded_separately",4),"min_brushed_oil_g","min_salt_g","min_dark_pepper_g"),
    g("Roast",interval("uncovered_roast_s",600,900),eq("opaque_fillets",4),"fork_flake_N","separated_flake_g"),
    g("Squeeze lemon","herbs_on_plate_g","steamed_broccoli_g","lemon_on_plate_g","squeezed_juice_g")),
"03C5": (
    g("crumb mix","peeled_apple_g","removed_cores_g","sliced_apple_g","butter_crumb_g","fork_press_N","oats_on_top_g"),
    g("5 minutes",at_least("bake_s",300),"golden_crumb_g","knife_probe_N","soft_apple_g",at_least("cool_s",600)),
    g("Spoon out","cream_on_filling_g","plated_crumb_g","plated_apple_g")),
"04C1": (
    g("microwave",eq("microwave_W_at_load",600),at_least("microwave_s",120),"paper_gain_g",eq("slit_tofu",4),eq("cheese_inserts",4)),
    g("brown both sides",eq("starch_wrapped_nori",4),around("fry_s",300),"min_face_brown_g","turn_torque_Nm"),
    g("Turn to gloss","min_sauce_film_g",eq("enclosed_cheese",4))),
"04C2": (
    g("Mash",eq("peeled_bananas",2),"fork_work_J",eq("mixed_eggs",2),"retained_pulp_g"),
    g("three batches",eq("two_piece_batches",3),eq("pancakes_turned",6),"min_face_brown_g"),
    g("soft centre",eq("plated_pancakes",6),"overlap_area_mm2","sugar_on_stack_g","mint_g","centre_cut_work_J","lift_N")),
"04C3": (
    g("slit halfway",eq("hinged_pockets",6),"shredded_shiso_g","meat_mix_J","separate_sauce_g","min_starch_g","min_filling_g"),
    g("turn each",at_least("covered_first_s",300),eq("turned_halves",6),interval("covered_second_s",120,180),"sauce_reduction_g",eq("raw_pork_g",0)),
    g("Plate all six","shiso_on_plate_g",eq("intact_filled",6),"min_sauce_g")),
"04C4": (
    g("translucent","soft_onion_g",at_least("mushroom_fry_s",600),at_least("garlic_fry_s",120),around("wine_reduced_fraction",.5)),
    g("Reserve 100ml",at_least("pasta_boil_s",480),around("reserved_water_ml",100),"cream_simmer_s","water_returned_g","toss_J"),
    g("mixed leaf salad","min_sauced_pasta_g","salad_on_side_g","parsley_in_pasta_g")),
"04C5": (
    g("steam-dry",at_least("potato_boil_s",480),"drain_ml","steam_dry_g","oil_on_potato_g"),
    g("then sit the salmon fillets on top",at_least("potato_roast_s",1200),around("potato_toss_at_s",600),"softened_leek_g",at_least("garlic_fry_s",60),eq("fish_roast_J",0),"grill_heat_J",eq("raw_fish_g",0)),
    g("Serve with","leek_sauce_g","plated_chives_g","plated_capers_g","plated_rocket_g")),
"05C1": (
    g("Halve each thigh","halved_thighs",eq("lost_halves",0),"soft_onion_g",at_least("chicken_fry_s",300),at_least("garlic_fry_s",60),"browned_edges_g"),
    g("eight balls",at_least("covered_simmer_s",300),eq("thyme_left_g",0),"crumb_g",eq("formed_dumplings",8),"min_cheese_g",at_least("uncovered_bake_s",300)),
    g("golden brown","min_golden_area_mm2",eq("raw_chicken_g",0),"parsley_on_stew_g")),
"05C2": (
    g("Boil",at_least("potato_boil_s",1200),"drain_ml","cooling_K"),
    g("Halve each",eq("potato_halves",32),"mayo_bound_g","vinaigrette_mix_J","toss_J"),
    g("separate bowl","chopped_parsley_g","small_bowl_net_g","salad_left_g")),
"05C3": (
    g("dry-fry","toasted_spices_g","reserved_spices_g","grated_carrot_g","boiling_stock_g"),
    g("stick blender",at_least("lentil_simmer_s",900),"swollen_lentils_g","blender_work_J","puree_g"),
    g("warmed naan","yogurt_on_soup_g","reserved_spices_on_soup_g","warmed_naans_g")),
"05C4": (
    g("both sides","sliced_king_oyster_g","removed_enoki_roots_g","separated_enoki_g",eq("seasoned_faces",4)),
    g("Wrap in foil",around("min_sear_face_s",90),around("max_sear_face_s",90),"min_browned_area_mm2",eq("turned_steaks",2),around("min_foil_rest_s",300),"carryover_J"),
    g("seven slices",eq("steak_a_slices",7),eq("steak_b_slices",7),eq("plates_with_one_steak",2),"oblique_cut_J","pan_residue_in_sauce_g","min_mushroom_sauce_g","plated_salad_g")),
"05C5": (
    # More frequent stirring is fine; the last short heating interval need not reach 30 s.
    g("stiff peaks","microwave_energy_J","melt_stir_J",
      ("max_unstirred_heat_s",None,around("max_unstirred_heat_s",30)[2]),eq("solid_chocolate_g",0),"soft_peak_mm","stiff_peak_gain_mm","whisk_work_J"),
    g("fold in","initial_mix_J","fold_work_J","last_foam_fold_J","retained_air_ml",at_least("min_chill_s",300),"min_cooling_K","min_structure_gain"),
    g("shavings",eq("glasses_with_cream",4),eq("glasses_with_shavings",4),"min_set_mass_g")),
"06C1": (
    g("soften",interval("onion_fry_s",480,600),at_least("aromatics_s",60),eq("cut_thighs",3),"coated_meat_g"),
    g("simmer uncovered",at_least("meat_fry_s",300),at_least("uncovered_simmer_s",300),"reduction_g",eq("raw_chicken_g",0)),
    g("two plates",eq("plates_with_rice_and_chicken",2),"yogurt_stir_J","garnish_g","lime_on_side_g")),
"06C2": (
    g("chill","rubbed_crumb_g","pastry_fold_J",at_least("chill_s",600),"fruit_filling_g","glaze_reserved_g"),
    g("12 bases",around("rolled_mm",3),eq("filled_wells",12),eq("glazed_seals",12),eq("vent_cuts",12),interval("bake_s",900,1200)),
    g("dusting","min_golden_area_mm2","cooling_before_release_K","icing_on_pies_g","filling_left_g")),
"06C3": (
    g("in parallel","overlap_mash_beef_s","seared_beef_g","quartered_mushroom_g",around("herb_mushroom_s",300),"soft_onion_g"),
    g("thick gravy",at_least("covered_beef_s",300),"tender_meat_g","gravy_reduction_g",at_least("swede_alone_s",300),interval("combined_boil_s",900,1200),"drain_ml","mash_work_J"),
    g("long-stem broccoli","beef_on_mash_g","gravy_on_mash_g","broccoli_on_plate_g")),
"06C4": (
    g("Halve each","sliced_scallop_g",eq("unsliced_at_immersion",0),"boiling_water_g"),
    g("immerse",interval("min_immersion_s",5,10),interval("max_immersion_s",5,10),"cold_bath_cooling_K","drain_ml","dressing_mix_J"),
    g("lift a slice","scallop_on_leaves_g","dressing_on_scallop_g","slice_lift_N")),
"06C5": (
    g("round loaf","dusted_sheet_g","rubbed_butter_g","knife_mix_J",around("loaf_diameter_cm",20)),
    g("deep cross",eq("intersecting_scores",2),at_least("bake_s",300),"base_tap_N","tap_resonance_Hz"),
    g("Slice across",at_least("covered_rack_cool_s",300),"cross_section_mm2","spread_butter_g")),
"07C2": (
    g("Quarter",eq("quarters",4),"removed_core_g","shredded_cabbage_g"),
    g("cover with a lid",at_least("covered_s",600),"covered_stir_J",at_least("uncovered_s",600),"reduction_g"),
    g("until tender","served_tender_cabbage_g","served_onion_g")),
"07C3": (
    g("caramelised","melted_butter_g",at_least("covered_onion_s",600),at_least("sugar_cook_s",1200),"stir_J","golden_onion_g",eq("burnt_g",0)),
    g("simmer","garlic_g","roux_g","wine_in_stock_g",interval("covered_simmer_s",900,1200),"grill_energy_J","toasted_bread_g"),
    g("two toasted",eq("bowls_with_two_toasts",4),"min_gruyere_melt_g","min_toast_buoyancy_N")),
"07C4": (
    g("pour over","stock_transfer_ml","sliced_onion_g","sliced_pepper_g","diced_cucumber_g"),
    g("10 mins",at_least("covered_hydration_s",600),"absorbed_stock_g",eq("pooled_stock_g",0),"fork_work_J"),
    g("pine nuts","crumbled_feta_g","pesto_in_salad_g","pine_nuts_on_food_g")),
"07C5": (
    g("Cut slits",eq("washed_dried",13),eq("braced_potatoes",13),at_least("min_slits",2),"min_ligament_mm",eq("detached_ends",0)),
    g("Baste","min_oil_in_slits_g","crushed_garlic_g",at_least("roast_s",600),("baste_at_s",240,360),"min_baste_g"),
    g("tender throughout",eq("tender_cores",13),"min_golden_crust_g","min_support_N")),
"08C1": (
    g("rinsed","soft_onion_g",at_least("onion_pre_spice_heat_s",300),at_least("onion_pre_spice_window_s",300),around("spice_fry_s",180),"rinsed_rice_g","coated_rice_g"),
    g("leave to stand",at_least("covered_rice_s",600),interval("covered_stand_s",600,900),eq("early_lid_opens",0),at_least("poach_s",600),"removed_skin_g","fish_flakes_g",interval("egg_simmer_s",270,300),"egg_cooling_K",eq("egg_quarters",16)),
    g("Serve hot","hot_rice_g","fish_in_rice_g","egg_in_rice_g","fresh_herb_g")),
"08C2": (
    g("rhubarb",around("fruit_simmer_s",600),"compote_g","compote_cooling_K","melted_butter_g",at_least("butter_cool_s",600),"sifted_flour_g"),
    g("marbled","fold_work_J","chips_in_batter_g","compote_swirl_mm","custard_on_batter_g",at_least("bake_s",600),at_least("tin_cool_s",600)),
    g("zig-zag","set_crumb_g","microwave_energy_J","drizzle_on_crumb_g","cut_work_J")),
"08C3": (
    g("croutons","torn_bread_g","bread_oil_g",interval("crouton_bake_s",480,600),at_least("bread_turns",2),"golden_crouton_g"),
    g("Turn the chicken",eq("oiled_breasts",2),at_least("pan_preheat_s",60),at_least("first_face_s",240),at_least("second_face_s",240),eq("turned_breasts",2),"core_probe_N",eq("raw_meat_g",0)),
    g("remaining dressing","crushed_garlic_g","mashed_anchovy_g","torn_lettuce_g","chicken_strips_g","toss_J","croutons_on_salad_g","dressing_drizzle_g","shaved_parmesan_g")),
"08C4": (
    g("make a paste","soy_paste_g","sauce_mix_J","mince_breakup_J"),
    g("Stir-fry",around("mince_fry_s",480),"browned_pork_g",interval("soak_s",300,600),interval("vegetable_fry_s",120,180),"noodle_drain_ml"),
    g("toss until coated","toss_work_J","sauce_on_noodles_g","served_pork_g")),
"08C5": (
    g("Score thick muscle","score_depth_mm",eq("halves",2),at_least("piercings",2),"min_flour_g"),
    g("skin down",eq("skin_first_contacts",2),eq("turned_halves",2),"min_skin_brown_g",eq("raw_centre_g",0)),
    g("pour over","paper_oil_g","browned_butter_g","parsley_heat_J","lemon_sauce_on_meat_g","beans_on_plate_g","tomatoes_on_plate_g")),
"09C1": (
    g("translucent","soft_onion_g",at_least("garlic_fry_s",60),at_least("rice_toast_s",120),"coated_rice_g"),
    g("ladleful",at_least("stock_additions",2),"first_absorbed_g","loaded_stir_J",around("rice_simmer_s",1200),"tender_grain_g"),
    g("Spoon into bowls","parmesan_in_rice_g","mascarpone_in_rice_g","basil_in_rice_g","min_rice_in_bowl_g")),
"09C2": (
    g("Beat in",eq("lined_sheets",2),"butter_sugar_cream_g","egg_mix_J","sifted_flour_g","chips_in_dough_g"),
    g("15 on each",eq("first_sheet",15),eq("second_sheet",15),eq("unique_dough_ids",30),interval("min_bake_s",480,600),interval("max_bake_s",480,600),"min_browned_edge_g"),
    g("break one open",eq("racked_ids",30),"rack_cooling_K","broken_crumb_mm2","sample_plate_g")),
"09C3": (
    g("toss in","cornflour_on_beef_g","spice_on_beef_g","crisp_beef_g","drain_paper_gain_g","oil_removed_g"),
    g("Bubble",at_least("vegetable_fry_s",180),eq("charred_garlic_g",0),"sauce_mix_J",at_least("sauce_bubble_s",120),"return_toss_J"),
    g("on noodles","min_coated_beef_g","crackers_g","red_chilli_on_top_g","green_onion_on_top_g")),
"09C4": (
    g("bacon",interval("onion_bacon_s",480,600),"soft_onion_g","cooked_bacon_g",at_least("flour_fry_s",120)),
    g("shellfish",interval("covered_potato_s",600,720),"milk_stir_J",at_least("fish_simmer_s",240),at_least("shellfish_simmer_s",60)),
    g("crusty bread","cooked_fish_g","cream_in_chowder_g","served_parsley_g","bread_on_side_g")),
"09C5": (
    g("Soak","cut_piece_g",at_least("soak_s",600),"drain_ml","blot_gain_g"),
    g("180 C",("first_oil_C",155,165),at_least("first_fry_s",300),eq("pieces_left_in_oil",0),("second_oil_C",175,185),"second_fry_s","min_crust_g"),
    g("Toss to coat","syrup_reduction_g",eq("heat_at_syrup_transfer_W",0),"min_syrup_g","sesame_on_food_g","lined_tray_load_N")),
"10C1": (
    g("quarters","tomato_wash_ml","quartered_tomato_g","removed_core_g","diced_vegetables_g",around("soften_s",600),("soften_stirs",2,3)),
    g("stirring twice","puree_g",at_least("covered_stew_s",600),"hot_stock_ml","stock_pour_stir_J",at_least("stock_cook_s",600),at_least("stock_stirs",2),eq("bay_in_blender_g",0),"immersion_blade_J","puree_reheat_J"),
    g("cream spiral","min_hot_soup_g","min_cream_g",eq("bread_slices",4),eq("bay_on_plate_g",0))),
"10C2": (
    g("fine crumbs","dry_mix_J","rubbed_crumb_g",around("microwave_s",30),"warm_milk_g","lemon_in_milk_g"),
    g("four scones","knife_mix_J",("fold_count",2,3),around("dough_depth_cm",4),eq("first_cut",4),eq("recut",4),"min_egg_glaze_g",at_least("min_tray_before_load_C",130),at_least("bake_s",600)),
    g("split and serve","min_rise_mm","min_golden_area_mm2","cooling_K",eq("split_scones",8),"min_jam_g","min_clotted_cream_g")),
"10C3": (
    g("soften",at_least("onion_fry_s",300),at_least("aromatics_s",60),"peeled_chunks_g","paste_mix_J"),
    g("uncovered","boiling_liquid_g","uncovered_simmer_s","tender_potato_g","wilted_spinach_g","lime_juice_g"),
    g("roasted peanuts","min_curry_on_rice_g","peanuts_on_food_g")),
"10C4": (
    g("Beat","boil_energy_J","chopped_pancetta_g","grated_cheese_g",eq("beaten_eggs",3),eq("bruised_cloves",2)),
    g("off the heat","covered_spaghetti_s","al_dente_g",around("pancetta_fry_s",300),"crisp_pancetta_g",eq("garlic_left",0),"tongs_load_N",eq("heat_at_egg_addition_W",0),"pasta_water_returned_g",eq("scrambled_egg_g",0)),
    g("twist","fork_torque_Nm","pasta_coating_g","cheese_on_top_g","pepper_on_top_g")),
"10C5": (
    g("sixteen batons",eq("asparagus_halves",8),eq("carrot_batons",16),eq("microwave_W_at_load",600),at_least("microwave_s",90),"drain_ml"),
    g("seam down",eq("seasoned_slices",8),eq("seam_first",8),interval("shortest_roll_fry_s",240,300),interval("longest_roll_fry_s",240,300),"min_brown_g",eq("raw_pork_g",0)),
    g("cross-section","min_sauce_g","section_area_mm2",eq("rolls_with_one_half_and_two_batons",8))),
}

# One definition for the online judge, event replay and kitchen diagnostics.
TIME_BOUNDS = {(task,field):(lo,hi) for task,stages in RULES.items()
               for _,limits in stages for field,lo,hi in limits if field.endswith("_s")}
TIME_BOUNDS["07C1","face_contact_s"] = (51,69)


def time_ok(task, field, elapsed):
    import math
    if type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("invalid measured duration " + field)
    lo,hi = TIME_BOUNDS[task,field]
    if lo is None and hi is None:
        return elapsed > 0
    return (lo is None or elapsed >= lo-1e-6) and (hi is None or elapsed <= hi+1e-6)
