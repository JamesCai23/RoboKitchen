"""Instrumented appliance checks. Only the private verifier can drive a joint."""

import json
import time

from robokitchen import data

from .reset import setup
from .suite import STATIONS


def rooms(dataset):
    """Probe the station rooms present in either the legacy or expanded dataset."""
    installed = [room for room in STATIONS if (dataset / "scenes" / room).is_dir()]
    if not installed:
        raise ValueError("No station kitchens in the installed dataset")
    return installed


def assess(fn, plan, records):
    """Check measured trajectories rather than commanded valve targets."""
    first, low, high, opened, end = records
    probes = [first, high, end]
    active = [fn["oven"], fn["tap"], fn["oven_dial"], *fn["dials"]]
    active += [fn[key] for key in ("hood", "washer", "washer_dial") if key in fn]
    if fn.get("second_tap"):
        active.append(fn["second_tap"]["id"])
    checks = {
        "reset": all(first["state"][key] < 0.05 for key in active),
        "shutdown": all(end["state"][key] < 0.05 for key in active)
        and not any(end["watts"]),
        "cold_rack": first["oven"][1] < 23 < end["oven"][0]
        and end["oven"][1] > first["oven"][1] + 0.1,
        "oven": first["oven"][0] < low["oven"][0] < high["oven"][0]
        and end["oven"][0] < opened["oven"][0],
        "meter": first["liquid"][0] == 0 < low["liquid"][0] < high["liquid"][0]
        and end["liquid"][0] == 0,
        "drain": end["liquid"][1] > 200
        and abs(end["liquid"][1] - end["liquid"][2]) < 1
        and end["liquid"][3] < 1,
        "observations": all(
            p["joints"] == 20
            and p["sensors"]["thermal"]["valid_pixels"] > 0
            and p["sensors"]["audio"]["available"]
            for p in probes
        ),
    }
    for tap in [fn["tap"]] + ([fn["second_tap"]["id"]] if "second_tap" in fn else []):
        checks[tap + "_response"] = (
            0.15 < low["state"][tap] < high["state"][tap] and high["state"][tap] > 0.65
        )
    for i, (dial, site) in enumerate(zip(fn["dials"], plan["burners"], strict=True)):
        vessel = (site.get("vessel") or "").split("/")[-1]
        checks[dial + "_travel"] = (
            0.15 < low["state"][dial] < high["state"][dial]
            and high["state"][dial] > 0.65
        )
        if not vessel and fn["kind"] == "induction":
            checks[dial + "_unloaded"] = high["watts"][i] == low["watts"][i] == 0
            continue
        checks[dial + "_power"] = (
            0 < low["watts"][i] < high["watts"][i] <= site["watts"]
            and end["watts"][i] == 0
        )
        if vessel:
            checks[vessel + "_coupling"] = (
                all(p["contacts"].get(dial) == vessel for p in records)
                and high["pots"][vessel]["heat_J"] > 1000
            )
            checks[vessel + "_heat"] = (
                first["pots"][vessel]["base"]
                < low["pots"][vessel]["base"]
                < high["pots"][vessel]["base"]
                and end["pots"][vessel]["base"] < opened["pots"][vessel]["base"]
            )
            checks[vessel + "_handle"] = (
                first["pots"][vessel]["handle"]
                < end["pots"][vessel]["handle"]
                < end["pots"][vessel]["base"]
            )
    if fn.get("washer"):
        checks["wash"] = (
            high["wash"][0] > 2
            and high["wash"][1] > first["wash"][1]
            and end["wash"][0] == opened["wash"][0]
        )
    if fn.get("hood"):
        checks["extraction"] = (
            first["smoke"][1] == 0 < low["smoke"][1] < high["smoke"][1]
            and high["smoke"][0] < 0.5
        )
    if fn.get("cold"):
        for i, key in enumerate(("cold", "freezer")):
            if not fn.get(key):
                continue
            checks[key + "_recovery"] = (
                first["cold"][i] + 0.4 < opened["cold"][i]
                and end["cold"][i] < opened["cold"][i] - 0.02
            )
        checks["goods"] = bool(end["stock"]) and all(
            4 < t < end["cold"][0] for t in end["stock"].values()
        )
    return checks


def instrument(app, out, room, k):
    from robokitchen.backends.isaacsim.robot_camera import RobotCamera
    from robokitchen.renderers.audio.microphone import Microphone

    scene = f"scenes/{room}/scene.usda"
    dst = out / room
    (dst / "frames").mkdir(parents=True)
    root = data.asset_path(scene).parent
    fn = json.loads((root / "function.json").read_bytes())
    pose = fn["parking"]["hob"]
    pan = next(iter(fn["vessels"]))
    spec = dict(
        scene=scene,
        goal={"pan": pan},
        portion="tofu",
        parking_m=pose[:2] + [0],
        heading_rad=pose[2],
    )
    k = setup(app, spec, k)
    live = k.live
    m = live.model
    k.microphone = Microphone()
    cam = RobotCamera(k, True)
    results = []
    start = k.t

    def record(tag, count):
        before = time.perf_counter()
        for _ in range(count):
            k.step(3)
        wall = time.perf_counter() - before
        row = dict(
            tag=tag,
            rtf=count * 0.05 / wall,
            t=k.t - start,
            state=live.state,
            liquid=[m.water_flow, m.supplied, m.drained, m.volume],
            watts=m.power,
            contacts=live.contacts,
            pots={name: vars(p).copy() for name, p in m.pots.items()},
            oven=[m.oven_C, m.rack_C],
            wash=[m.wash_s, m.wash_C],
            cold=[m.cold_C, m.ice_C],
            stock=m.goods.copy(),
            smoke=[m.smoke, m.captured],
            joints=len(k.state()["joint_positions"]),
        )
        if tag in ("start", "high", "cooled"):
            row["sensors"] = cam.capture(dst, len(results), k.t - start)
        results.append(row)
        (dst / "evidence.json").write_text(
            json.dumps(results, indent=2, allow_nan=False)
        )

    def drive(names, value):
        for name in names:
            if name:
                live.command(name, value)

    record("start", 10)
    # One unit of passive tracer tests removal independently of cooking.
    if fn.get("hood"):
        m.smoke = 1.0
    group = fn["dials"] + [
        fn["tap"],
        fn.get("oven_dial"),
        fn.get("washer_dial"),
        fn.get("hood"),
    ]
    if fn.get("second_tap"):
        group.append(fn["second_tap"]["id"])
    drive(group, 0.35)
    record("low", 36)
    drive(group, 0.92)
    record("high", 65)
    drive(group, 0.0)
    doors = fn.get("cold", []) + fn.get("freezer", [])
    drive(doors, 0.6)
    record("open", 45)
    drive(doors, 0.0)
    record("cooled", 185)
    cam.close()
    k.microphone = None
    return k, assess(fn, live.plan, results)


def run(app, out, selected=None):
    k = None
    all_checks = {}
    installed = rooms(data.root())
    if selected is None:
        selected = installed
    if not selected or not set(selected) <= set(installed):
        raise ValueError("Uninstalled appliance test room")
    for room in selected:
        k, all_checks[room] = instrument(app, out, room, k)
        print(
            "APPLIANCES",
            room,
            [key for key, ok in all_checks[room].items() if not ok],
            flush=True,
        )
        (out / room / "checks.json").write_text(json.dumps(all_checks[room], indent=2))
        if selected == installed:
            (out / "checks.json").write_text(json.dumps(all_checks, indent=2))
    k.subscription = None
    if not all(all(q.values()) for q in all_checks.values()):
        raise RuntimeError("Appliance regression. Inspect checks.json")
