"""Off-site acceptance run. Does not open the viewer socket or touch its state."""

import json
import os
import traceback
from pathlib import Path
import numpy as np
from worker import app, Kitchen, carb
from pxr import UsdGeom, PhysicsSchemaTools, UsdPhysics as P


def exercise(folder):
    k = Kitchen(app)

    def advance(steps):
        while steps:
            k.step(min(4, steps))
            steps -= min(4, steps)

    def xyz(name):
        return k.read(name)[0]

    def watch(items):
        return {n: xyz(n).copy() for n in items}

    def delta(ref):
        return {
            n: round(float(np.linalg.norm(xyz(n) - p)) * 1000, 3)
            for n, p in ref.items()
        }

    def snapshot(name):
        for _ in range(7):
            frame = k.frame()
        (folder / (name + ".jpg")).write_bytes(frame)

    bodies = {
        p.GetName(): p
        for p in k.stage.GetPrimAtPath("/World").GetChildren()
        if p.HasAPI(P.RigidBodyAPI)
    }
    cold = [
        s
        for s in bodies
        if s.startswith(
            (
                "drink_",
                "bottle_",
                "tin_",
                "cup_",
                "sachet_",
                "oat_milk_",
                "gelato_",
                "ribeye_",
                "frozen_",
                "condiment_",
                "butter_",
                "citrus_",
                "sausage_",
            )
        )
    ]
    items = cold + [
        "jam",
        "oil",
        "pepper",
        "salt",
        "detergent",
        "kettle",
        "knife",
        "spatula",
        "bowl",
        "board",
        "whisk",
        "spoon",
        "wok",
        "skillet",
        "can_0",
        "can_1",
        "can_2",
        "can_3",
        "cleaner",
        "red_cleaner",
        "hot_sauce",
        "juice",
    ]
    assert len(set(items)) == len(items) and len(cold) == 65
    assert all(
        not bodies[n].GetAttribute("physics:kinematicEnabled").Get() for n in items
    )
    assert not any(n.startswith(("robot_", "bite_")) for n in bodies)
    initial = watch(items)
    advance(165)
    ref = watch(items)
    rest = delta(initial)
    advance(30)
    drift = delta(ref)
    stats = {
        "rigid_bodies": len(bodies),
        "stock": len(cold),
        "settle_mm": rest,
        "drift_mm": drift,
        "initial": k.live.stats,
    }
    print("PROBE WAIT", len(cold), max((drift[x], x) for x in cold), flush=True)
    k.camera("table")
    snapshot("tote")
    mesh = UsdGeom.Mesh(k.tote)
    tags = np.asarray(k.tote.GetCustomDataByKey("toteRegions"))
    rest = np.asarray(mesh.GetPointsAttr().Get(0))

    def bag():
        x = np.asarray(mesh.GetPointsAttr().Get())
        tr = np.array(mesh.ComputeLocalToWorldTransform(0))
        world = x @ tr[:3, :3] + tr[3, :3]
        pos, rot = k.read("tote_insert")
        return (world - pos) @ rot

    first = bag()
    # Select the upper reinforced band by rest height in the authored asset.
    rim = (tags == 3) & (rest[:, 2] > 0.31)
    assert rim.sum() > 50

    def height(x):
        return round(1000 * float(x[rim, 2].mean() - x[:, 2].min()), 2)

    stats["bag_mm"] = {"standing": height(first)}
    stats["groceries_m"] = {
        n: xyz(n).tolist() for n in ("banana", "zucchini_00", "squash_tip", "pasta")
    }
    print("PROBE BAG", stats["bag_mm"], stats["groceries_m"], flush=True)
    k.camera("pantry")
    snapshot("pantry")
    for view in ("room", "prep", "terrace", "stove", "sink", "fridge"):
        k.camera(view)
        snapshot(view)
    k.live.set("freezer", 1)
    k.live.set("fridge", 1)
    advance(205)
    k.camera("freezer")
    snapshot("cold")
    k.camera("fridge")
    snapshot("loaded")
    stats["open"] = k.live.stats
    stats["stock_at_open_m"] = {n: xyz(n).round(5).tolist() for n in cold}
    k.live.set("fridge", 0)
    k.live.set("freezer", 0)
    advance(210)
    stats["closed"] = k.live.stats
    stats["return_mm"] = delta({n: ref[n] for n in cold})
    print(
        "PROBE DOORS",
        stats["closed"]["degrees"],
        max((x, n) for n, x in stats["return_mm"].items()),
        flush=True,
    )
    k.live.set("drain", 0)
    k.live.set("tap", 1.0)
    k.live.set("dial_0", 0.45)
    advance(85)
    stats["low"] = k.live.stats
    k.camera("sink")
    snapshot("running")
    for i in range(4):
        k.live.set("dial_" + str(i), 1.0)
    k.live.set("drain", 1)
    advance(260)
    stats["high"] = k.live.stats
    k.camera("stove")
    snapshot("fire")
    for name in ["tap", *k.live.dials]:
        k.live.set(name, 0.0)
    advance(120)
    stats["off"] = k.live.stats
    print("PROBE FLOW", stats["off"], flush=True)

    # Push each rigid body at its own origin and sample the measured PhysX pose.
    def lift(names, acceleration, cap=24.0):
        k.step(1, before_substep=lambda: push(names, acceleration, cap))

    def push(names, acceleration, cap):
        for n in names:
            obj = bodies[n]
            key = PhysicsSchemaTools.sdfPathToInt(str(obj.GetPath()))
            mass = obj.GetAttribute("physics:mass").Get()
            k.sim.apply_force_at_pos(
                k.sid,
                key,
                carb.Float3(0.0, 0.0, min(cap, float(mass * acceleration))),
                carb.Float3(*xyz(n).tolist()),
                "Force",
            )

    k.camera("table")
    snapshot("standing")
    stats["bag_mm"]["after_appliances"] = height(bag())
    ref = watch(items)
    for _ in range(3):
        lift(items, 14)
    stats["up_force_delta_mm"] = delta(ref)
    # A stack can move as a unit. Test its members again with just one force at a time.
    advance(50)
    lifts = {}
    for name in items:
        start = xyz(name)[2]
        for _ in range(3):
            lift([name], 18)
        lifts[name] = round(float(xyz(name)[2] - start) * 1000, 3)
        advance(10)
    stats["single_lift_z_mm"] = lifts
    # The lowest cup can bear two others. Retry low responses with extra load
    # while keeping the same 24 N limit as the default viewer.
    retry = {}
    for name, dz in lifts.items():
        if dz >= 1.0:
            continue
        start = xyz(name)[2]
        for _ in range(3):
            lift([name], 45)
        retry[name] = round(float(xyz(name)[2] - start) * 1000, 3)
        advance(20)
    stats["stack_lift_z_mm"] = retry
    print("PROBE STACK", retry, flush=True)
    print(
        "PROBE SINGLE",
        len(lifts),
        sorted((x, n) for n, x in lifts.items())[:10],
        flush=True,
    )
    print(
        "PROBE FORCE",
        len(items),
        sorted((x, n) for n, x in stats["up_force_delta_mm"].items())[:9],
        flush=True,
    )
    k.pick([0.45, 0.55])
    stats["table_pick"] = k.selected
    print("PROBE PICK", k.selected, flush=True)
    k.release()
    origin = xyz("tote_insert").copy()
    before = bag()
    # Loaded groceries weigh about 37 N. Use the viewer's upper range.
    for _ in range(6):
        lift(["tote_insert"], 360, cap=70.0)
    moved = bag()
    stats["bag_mm"].update(
        lift=round(1000 * float(xyz("tote_insert")[2] - origin[2]), 2),
        panel_motion=round(
            1000 * float(np.max(np.linalg.norm((moved - before)[tags == 0], axis=1))), 2
        ),
    )
    print("PROBE TOTE", stats["bag_mm"], flush=True)
    k.reset()
    advance(20)
    stats["reset"] = k.live.stats
    (folder / "acceptance.json").write_text(json.dumps(stats, indent=2) + "\n")
    for n in ["fridge", "freezer"]:
        assert stats["open"]["degrees"][n] > 90 and stats["closed"]["degrees"][n] < 4
    assert max(stats["return_mm"].values()) < 25
    assert (
        stats["initial"]["flow_ml_s"] == 0 and sum(stats["initial"]["burners_W"]) == 0
    )
    assert stats["low"]["flow_ml_s"] > 95 and stats["low"]["drained_ml"] == 0
    assert stats["high"]["drained_ml"] > 0 and abs(stats["high"]["residual_ml"]) < 0.05
    assert 0 < stats["low"]["burners_W"][0] < stats["high"]["burners_W"][0]
    assert min(stats["high"]["burners_W"]) > 1800
    assert min(stats["high"]["pans_C"].values()) > 22.3
    for key in ["off", "reset"]:
        assert stats[key]["flow_ml_s"] == 0 and sum(stats[key]["burners_W"]) == 0
    assert not stats["reset"]["volume_ml"]
    assert min(stats["up_force_delta_mm"].values()) > 0.5
    assert min((lifts | retry).values()) > 0.5
    for name in ("standing", "after_appliances"):
        assert stats["bag_mm"][name] > 265
    assert stats["table_pick"] == "tote_insert"
    assert stats["bag_mm"]["lift"] > 1 and stats["bag_mm"]["panel_motion"] > 0.1
    for pos in stats["groceries_m"].values():
        assert np.linalg.norm(np.array(pos[:2]) - [0.95, -2.32]) < 0.22
    print("PROBE PASS", flush=True)


if __name__ == "__main__":
    try:
        if not __debug__:
            raise RuntimeError("Probe requires Python assertions")
        folder = Path(os.environ["RK_REPORT"])
        folder.mkdir(parents=True, exist_ok=True)
        exercise(folder)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()
