"""Physical judge for 07C1. The private input is a native per-control snapshot."""
from math import ceil
from .decisions import verdict
from .physical import missed
from .inventory_judge import number
from .registry import check
from .recipe_rules import time_ok

LOTS = ("Flour","Eggs","Milk","BatchOil","Salt","FryingOil")
CLAUSES = {"mix":"whisk to a smooth batter", "wipe":"wipe it with some oiled kitchen paper",
           "turn":"Turn after about 1 min", "cook":"cook the second side about 1 min",
           "rest":"Measure and keep the rest of the batter", "plate":"Slide the single plain pancake onto its plate. Switch off the hob."}


def evaluate(contract, text, rows):
    hz = contract["timing"]["control_hz"]
    check(hz == 20, "clock mismatch")
    begun = {}
    previous = [0.,0.]
    tail = 0
    last = -1
    stable = {}
    for i,row in enumerate(rows):
        tick = row["tick"]
        last = tick
        check(type(tick) is int and i == tick and abs(number(row["t"])-i/hz) < 1e-5, "clock gap")
        if "tick_complete" in row:
            check(row["tick_complete"] == i, "native tick mismatch")
        eggs = row["eggs"]
        check(len(eggs)==2 and len({e["id"] for e in eggs})==2,"egg inventory")
        left = {k:number(row["left_g"][k]) for k in LOTS}
        contact = list(map(number,row["face_contact_s"]))
        brown = list(map(number,row["brown"]))
        check(len(contact)==len(brown)==2,"two contact faces required")
        check(all(-1e-7 <= a-b <= 1/hz+1e-6 for a,b in zip(contact,previous)), "invalid contact clock")
        previous = contact
        # The host starts with an empty portion ledger. The first positive
        # scoop records all five bowl lots, including their measured zeros.
        picked = number(row["picked_g"])
        portion = row["portion_lots_g"]
        bowl = row["bowl_lots_g"]
        check(isinstance(portion,dict),"missing picked lots")
        for lot in LOTS[:-1]:
            number(bowl[lot])
            if picked > 0 or portion:
                number(portion[lot])
        if not i:
            initial = left
            egg_ids = {e["id"] for e in eggs}
            check(not any(e["split"] for e in eggs) and all(x>0 for x in left.values())
                  and not any(contact+brown) and row["gel"]==row["mixed_fraction"]==row["film_g"]==0
                  and row["bowl_g"]==0 and row["induction_W"]==0, "invalid batter reset")
            # Stock is in grams. Milk and oil follow the instrument's density conversion.
            doses = {x["name"]:x["quantity"] for x in text["ingredients"]}
            check(doses["egg"]==2 and abs(initial["Eggs"]-sum(e["issued_g"] for e in eggs))<.01
                  and abs(initial["Flour"]-doses["plain flour"])<.01
                  and abs(initial["Salt"]-doses["salt"])<.01
                  and abs(initial["Milk"]-1.03*doses["milk"])<.01
                  and abs(initial["BatchOil"]-.92*15*doses["sunflower oil"])<.01
                  and abs(initial["FryingOil"]-.92*doses["frying oil"])<.01,"wrong issued quantities")
            continue
        check({e["id"] for e in eggs}==egg_ids, "replaced egg")
        egg_work = [number(e["seam_work_J"]) for e in eggs]+[number(e["wire_work_J"]) for e in eggs]
        if (min(egg_work)>0 and number(row["mixed_fraction"])>.95 and number(row["whisk_travel_m"])>0
                and all(number(bowl[k])>0 for k in LOTS[:-1])):
            begun.setdefault("mix",i)
        if (number(row["wipe_work_J"])>0 and number(row["pan_to_paper_J"])>0
                and left["FryingOil"]<initial["FryingOil"] and number(row["Tpan_C"])>100):
            begun.setdefault("wipe",i)
        if max(contact)>0 and "loaded" not in begun:
            begun["loaded"]=i
        if min(contact)>0 and picked>0:
            begun.setdefault("turn",i)
        if (min(brown)>0 and number(row["gel"])>.9 and number(row["vapour_g"])>0
                and number(row["radius_m"])>.08 and all(time_ok("07C1","face_contact_s",s) for s in contact)):
            begun.setdefault("cook",i)
        rest = (picked>0 and number(row["bowl_g"])>0
                and all(0<number(portion[k])<initial[k] and
                        abs(number(bowl[k])+number(portion[k])-initial[k])<.01 for k in LOTS[:-1]))
        # Weigh the remaining batter after the pour. The held physical state is
        # the retained inventory, independent of subsequent spring oscillation.
        reading = number(row["spring_scale_net_g"])
        if rest and "loaded" in begun and abs(reading-row["bowl_g"])<.1:
            begun.setdefault("weigh",i)
        support = list(map(number,row["support_N"]))
        check(len(support)==3, "support measurements missing")
        plate = (support[1]>0 and number(row["supported_by_plate"])>.99
                 and not row["gripped"] and not row["external"] and row["induction_W"]==0
                 and 0<=number(row["max_sheet_speed_m_s"])<.05
                 and abs(number(row["film_balance_g"]))<.01 and 0<number(row["film_g"])<row["picked_g"]
                 and abs(number(row["film_input_g"])-row["picked_g"])<.01
                 and all(time_ok("07C1","face_contact_s",s) for s in contact))
        end = dict(plated_pancakes=int(plate), pancakes_cooked=int("cook" in begun))
        stable = {"plate":plate,"rest":rest}
        tail = tail+1 if all(stable.values()) and not missed(end,contract["checkpoints"][-1]["limits"]) else 0
    check(last>=0, "no reset")
    pre = {k:k in begun and begun[k]<begun.get("loaded",last+1) for k in ("mix","wipe")}
    change = {k:k in begun for k in ("turn","cook")}
    if "cook" in begun and not all(time_ok("07C1","face_contact_s",s) for s in previous):
        begun.pop("cook")
    released = tail > ceil(hz*contract["timing"]["release_s"])
    facts = dict(pre, **change, plate=stable.get("plate",False),
                 rest=stable.get("rest",False) and "weigh" in begun)
    result = verdict(text,dict(goal=text["goal"],**CLAUSES),dict(goal=released,**facts),
                     dict(preparation=all(pre.values()),transformation=all(change.values()),served=released))
    return dict(result,steps=last,first_ticks=begun,release_s=max(0,tail-1)/hz,contact_s=previous)
