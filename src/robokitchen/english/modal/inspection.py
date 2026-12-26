"""English room and occlusion checks. These are acceptance requirements, never observed findings."""
from .evidence import plan


ROOMS = {
    "01": (
        "Show both work surfaces, the bag unloading route and the sink from the entry.",
        "Resolve the knife bevel, board grain and wear, the strainer basket, flexible bag lip and individual egg sockets.",
        "Align knife edge to separation plane, basket flange to drain, bag handles to grips and each egg to its tray."),
    "02": (
        "Show the path between twin steamers, the board, waste tub and wash station.",
        "Resolve rolled lid lips, perforated inserts, fill graduations, tapered carrot ends and a removable mesh screen.",
        "Check lid seats, steam insert feet above water, pot bottoms over the burner and the funnel outlet over the jug."),
    "03": (
        "Show the induction hob, serving pass and dishwasher with the lower rack fully extended.",
        "Resolve filter locking lugs, spray arm holes, rack stops and the squash skin, seed strands and cavity walls.",
        "Show rack guide contact, spray arm sweep, knife entry and the intended coil beneath the pan."),
    "04": (
        "Show hob, chilled shelf, service platters and the clearance to remove the stockpot.",
        "Resolve lobed peppers, pale ribs, attached seeds, thin curved skin, shelf clips and legible pack labels.",
        "Show the blade creating actual cut edges, locking lids and shelf lips supporting the labelled samples."),
    "05": (
        "Show the prep, wash and drying zones together with the opened dishwasher and return route.",
        "Resolve aubergine skin and seeds, water beads, paper fibres, sieve perforations and thin glass rims with highlights.",
        "Check wipe footprint against moisture transfer, glasses against mat, rack fingers against cups and sieve over bowl."),
    "06": (
        "Show the full aisle, both rear serving bays and both sides of the hot station.",
        "Resolve turner bevel, tapered thickness, open slots, bent neck, riveted grip, fluted dishes and heatproof trivets.",
        "Look along the griddle at blade insertion, check contact under the food, blade support on rest and vessel bases on trivets."),
    "07": (
        "Show both induction rings, spare pan rack, chilled shelf and full door travel.",
        "Resolve curved crepe pan walls, induction base construction, live indicators, carton seams, removable shelf clips and seals.",
        "Check coil overlap, indicator-to-zone assignment, leak location, shelf supports at all corners and the door stop."),
    "08": (
        "Show dirty and clean sinks, island crossing and both fill marks along the delivery path.",
        "Resolve aerators, two distinct valves, pitcher spout, removable baskets, drain channels and separate cleaning tools.",
        "Follow the stream from nozzle to basin, the pour from lip to vessel and each board to separate drying slots."),
    "09": (
        "Show the low station, column, labelled upper bays, open oven and the route between heights.",
        "Resolve ladle bowl curvature and wall thickness, handle junction, grooved rest, calibrated gauge and paired oven runners.",
        "Check liquid retention against the ladle cavity, pour lip against landing point, trays against runners and box clearance past the column."),
    "10": (
        "Show the corner fridge, fully open door, crate, oven and full aisle at reset and after release.",
        "Resolve refrigerator gasket, hinge offsets, clear drawers, shelf dates, crate handholds, vent and control markings.",
        "Track the door sweep and gasket contact, shelf overhang, tray support and aisle width from the same oblique and overhead views."),
}


# Ordered C1-C5, P, M, E in each kitchen. Deliberately kept separate from the recorder cue digest.
_OCCLUSIONS = {
    "01": [
        "Move the whisk clear before showing a continuous pale egg mixture inside the bowl.",
        "Expose the pan bottom at the paste fry before chicken and vegetables cover it.",
        "Show a cut face with unmelted chocolate pieces after lifting a centre portion.",
        "Clear the foam from the test sample and show its set before the jar is capped.",
        "Reveal both patty faces before closing each pitta.",
        "Spread both cuts in open tubs before lids conceal their counts.",
        "Lift the strainer into view and show the outlet again during the flow test.",
        "Reveal the bottom of the emptied bag and every egg slot before the fridge closes."],
    "02": [
        "Show the reserve plate as chicken leaves and returns before the pan lid closes.",
        "Reveal crisp tofu separately before greens cover either bowl.",
        "Show fish flakes in mash before the crumb coat hides them.",
        "Show all folded spacers leaving the dough before closing each steamer.",
        "Look under the sieve to distinguish curd flow from liquid retained above it.",
        "Show both waterlines relative to insert feet from the side before seating lids.",
        "Backlight the fitted screen after cleaning and before the flow test.",
        "Separate upper and lower trays in view before stacking the two cuts."],
    "03": [
        "Show cooled filling edge to edge before mash hides it.",
        "Open the sandwich seam in profile before coating masks the filling.",
        "Clear the lid and steam before judging each yolk and surrounding white.",
        "Reveal the thickest flaking edge before the fork covers it.",
        "Show the apple layer before crumbs and the bubbling perimeter after baking.",
        "Lift each basket clear to reveal water left in the spinner and the collection bowl.",
        "Inspect the spray sweep below the dishes before closing the door.",
        "Open both squash halves to show an empty seed cavity before cutting wedges."],
    "04": [
        "Use the oven window to inspect rising edges without opening the door.",
        "Show the baked top on the rack before icing covers possible collapse.",
        "Turn the charred shell inside up after removing flesh.",
        "Lift strands enough to reveal any liquid pool beneath the coated pasta.",
        "Expose the potato layer before adding leek sauce and fish.",
        "Keep the original label, tare and corresponding sample in one view before sealing.",
        "Look beneath the rack for obstructions after the four items are placed.",
        "Rotate opened pepper halves until the cavity, ribs and seeds are visible."],
    "05": [
        "Part a representative risen dumpling to reveal the interior after the intact batch is shown.",
        "Check the near edge of the dish for residual water before dressing.",
        "Show the reserved spice pile separately before the rest enters the blender.",
        "Show the mushroom and ham seam before pastry and the rested centre after cutting.",
        "Show stable peaks off the whisk and the mousse side profile before refrigeration.",
        "Reveal the core channel on both fruit batches before stacking wedges.",
        "Show glasses on the mat and each loaded rack before shutting the dishwasher.",
        "Lift the blotter off both layers to reveal moisture and slice overlap."],
    "06": [
        "Show golden onions before paste masks their colour and sauce before garnish.",
        "Show the filled wells before lids and the vent holes before sugar dusting.",
        "Expose the pan after each seared batch and the drained roots before mashing.",
        "Reveal bath depth and custard surface before sugar hides the set.",
        "Turn the loaf to expose the scored hinge and base during the tap test.",
        "Show both bowl interiors before travel and immediately after placing them in the rear bays.",
        "Use simultaneous side views of both vessel bases clear of the burners across the hold.",
        "Inspect blade entry at griddle height and show all six tortillas plus the parked blade at the final tick."],
    "07": [
        "Show a lifted underside and count each release before subsequent pancakes cover it.",
        "Show the cinnamon stick leaving the liquid and remaining outside the serving bowl.",
        "Show the toasted bread before cheese covers it and the soup beneath.",
        "Clear the lid, then rake through the grains before feta hides the bed.",
        "Show each intact underside before fanned slices conceal severed bases.",
        "Place a trimmed spear beside the batons before loading each basket.",
        "Keep the zone indicator visible beside each base during pan exchanges.",
        "Inspect the shelf underside, corners and seal before intact stock hides the dried area."],
    "08": [
        "Keep the poaching liquid receiver visible as the fish is lifted away.",
        "Show the swirl from above and a cut interior after lifting a blondie.",
        "Expose the chicken slice interior and croutons before dressing coats them.",
        "Spread the browned pork before dark sauce and noodles hide clumps.",
        "Show the emptied roasting tin and resting bird together before making gravy.",
        "Inspect both box rims and portions immediately before the lids close.",
        "View each meniscus at mark height after the pouring vessel clears it.",
        "Show both board faces during rinse and the final gap between the boards."],
    "09": [
        "Expose the rice surface between stock pours before cheese hides absorption.",
        "Separate tray views before stacking or cooling racks obscure cookie spacing.",
        "Reveal the drained beef coating before the final sauce toss.",
        "Show potatoes alone in the broth before fish and cream obscure them.",
        "Show the hollow shell and unbroken rim before adding cream and berries.",
        "Show each net mass and open contents before transport to the high bays.",
        "Show runners and tray clearance on both levels before the oven closes.",
        "Show each filled ladle above the liquid and all three bowl levels before the ladle is parked."],
    "10": [
        "Show all bay leaves outside the pot before blending removes their identity.",
        "Show a split scone crumb before applying jam and cream.",
        "Show the sweet potato texture before the spinach covers the pot.",
        "Show the pan clear of the heat source and the coating before grated cheese.",
        "Inspect the risen side profile before dimpling and cut crumb after cooling.",
        "Expose the pear core cuts and each counted box before sealing.",
        "Show the dry support, vent gap and live humidity indicator before closing the oven.",
        "Expose dated stock and shelf assignments before closure, then show the full aisle past the crate."],
}

CHECKS = {room+suffix: text for room, values in _OCCLUSIONS.items()
          for suffix, text in zip(("C1", "C2", "C3", "C4", "C5", "P", "M", "E"), values)}


def inspection(task_id):
    cue = plan(task_id)
    scene, assets, alignment = ROOMS[cue["kitchen"]]
    return {"id": task_id, "room_wide": scene, "utensil_and_food_detail": assets,
            "alignment": alignment, "critical_occlusion": CHECKS[task_id],
            "key_view": cue["view"], "blind_spot": cue["blind_spot"]}


if __name__ == "__main__":
    import json
    for key in CHECKS:
        print(json.dumps(inspection(key), ensure_ascii=False))
