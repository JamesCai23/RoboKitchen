"""Rescore a suite from recorded evidence. Never accept a stationary or corrupted success."""

import argparse
import json
import os
import re
import wave
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from robokitchen.harness.suite import check
from robokitchen.harness.workspace import catalog
from robokitchen.tasks import load_evaluator


def load(path):
    return json.loads(path.read_bytes())


def capture(directory, item, timestamp):
    """Decode the entire camera frame and bind its dimensions and time to this trial."""
    if item["time_s"] != timestamp:
        return False
    with Image.open(directory / item["rgb"]) as image:
        if image.size != (item["width"], item["height"]):
            return False
        image.load()
    return True


def sensors(directory, frames, duration):
    """Require ordered captures, calibrated dimensions and complete PCM packets."""
    previous = 0.0
    for item in frames:
        ir, mic = item["thermal"], item["audio"]
        t = item["time_s"]
        if not (
            previous < t <= duration
            and t == ir["time_s"] == mic["end_s"]
            and ir["valid_pixels"] > 0
            and mic["available"]
            and abs(mic["start_s"] - previous - mic["gap_s"]) < 1e-6
            and mic["gap_s"] >= 0
            and previous <= mic["start_s"] < t
        ):
            return False
        if not capture(directory, item, t):
            return False
        with (
            Image.open(directory / ir["path"]) as raw,
            Image.open(directory / ir["preview"]) as preview,
        ):
            a = np.asarray(raw)
            if not (
                raw.size
                == preview.size
                == (item["width"] // ir["stride"], item["height"] // ir["stride"])
                and a.ndim == 2
                and np.count_nonzero(a) == ir["valid_pixels"]
                and a.max() > 255
                and ir["scale_K"] == 0.01
                and ir["invalid"] == 0
            ):
                return False
            preview.load()
        with wave.open(str(directory / mic["path"]), "rb") as sound:
            n = round((t - mic["start_s"]) * 48000)
            if not (
                sound.getnchannels() == mic["channels"] == 2
                and sound.getsampwidth() == 2
                and sound.getframerate() == mic["sample_rate_hz"] == 48000
                and 0 < n == sound.getnframes() <= 4 * 48000
                and len(sound.readframes(n)) == 4 * n
            ):
                return False
        previous = t
    return len(frames) > 1


def near_miss(name, spec, trace):
    # Keep the successful history. Break exactly one final condition or required ordering.
    rows = trace[:]
    rows[-1] = r = deepcopy(rows[-1])
    goal = spec.get("goal", {})
    kind = goal.get("type")
    if name == "split_zucchini":
        r["knife_clear"] = False
    elif name == "close_fridge":
        r["freezer_deg"] = spec["closed_deg"] + 1
    elif kind == "cold":
        r["stock_m"] = 0.056
    elif kind == "wash":
        r["wash_C"] = 22.5
    elif kind == "oven":
        r["rack_C"] = goal["rack_C"] - 0.1
    elif kind == "access":
        r["travel"][goal["order"][-1]] = 0.10
    elif kind == "water":
        r["retained_ml"] = 25.1
    elif kind == "temper":
        r["pan_C"] = goal["pan_C"][0] - 0.1
    elif kind == "plate":
        r["supported"] = False
    elif kind == "dish":
        if spec.get("liquid_ml") and goal["method"] == "simmer":
            r["steam_g"] = 0.29
        elif spec.get("liquid_ml"):
            r["water_g"] = 4.9
        elif goal["brown"][0] > 0:
            r["brown"] = goal["brown"][0] - 0.001
        else:
            r["core_C"] = goal["serve_C"] - 0.1
    elif kind == "faucet":
        r["water_ml"]["volume"] = spec["goal"]["max_remaining_ml"] + 1
    elif kind == "preheat":
        r["pan_C"]["wok"] = spec["goal"]["wok_C"][1] + 1
    elif kind == "board":
        key = next(iter(spec["goal"]["targets_m"]))
        r["pieces"][key]["released"] = False
    elif kind == "cook":
        key = next(iter(spec["goal"]["targets"]))
        r["pieces"][key]["max_char"] = spec["goal"]["targets"][key]["max_char"] + 0.01
    else:
        raise ValueError(name)
    return rows


def wrong_order(order, trace):
    """Exchange two full travel histories without altering their dwell lengths."""
    a, b = order[:2]
    return [
        {**row, "travel": {**row["travel"], a: row["travel"][b], b: row["travel"][a]}}
        for row in trace
    ]


def qualify(name, src, spec, digest):
    header = load(src / "suite.json")
    pin = header["assets"]
    revision = pin.get("candidate_sha256", pin.get("revision"))
    record = load(src / "resets.json")[name]
    directory = src / record.get("folder", name)
    history = load(directory / "stationary.json")
    mod = load_evaluator(name)
    negative = mod.score(spec, history["rows"])
    cutting = name == "split_zucchini"
    path = directory / ("guide/integrated.json" if cutting else "fixture.json")
    trace = load(path)
    rows = trace["rows"]
    valid = mod.score(spec, rows)
    bad = mod.score(spec, near_miss(name, spec, rows))
    failed = sorted(k for k, v in bad.get("checks", {}).items() if not v)
    # The two original dedicated evaluators provide a single verdict.
    if "checks" not in bad and not bad["success"]:
        failed = [
            {"close_fridge": "freezer_deg", "split_zucchini": "knife_clear"}[name]
        ]
    duration = (len(rows) - 1) / spec["control_hz"]
    checks = {
        "definition": bool(
            re.fullmatch(
                "[0-9a-f]{64}" if "candidate_sha256" in pin else "[0-9a-f]{40}",
                revision or "",
            )
        )
        and header["definitions"][name]
        == digest
        == record["definition"]
        == history["definition"],
        "reset": history["ok"] and record["ok"],
        "static_rejected": not negative["success"],
        "physical_goal": valid["success"],
        "miss_rejected": not bad["success"] and len(failed) == 1,
        "within_budget": len(rows) - 1 <= spec["max_steps"],
        "view": capture(directory, history["initial"], 0.0),
    }
    order = spec.get("goal", {}).get("order", [])
    if len(order) >= 2:
        misordered = mod.score(spec, wrong_order(order, rows))
        checks["order_rejected"] = (
            not misordered["success"] and not misordered["checks"]["order"]
        )
    if cutting:
        checks["contact"] = bool(trace["checks"]) and all(trace["checks"].values())
        checks["final_view"] = all(
            capture(path.parent, trace["views"][key], duration)
            for key in ("stove", "prep")
        )
    else:
        checks["final_view"] = capture(directory, trace["view"], duration)
        checks["continuity"] = (
            trace["steps"] == len(rows) - 1
            and rows[: len(history["rows"])] == history["rows"]
        )
    if spec["category"] == "cook":
        samples = load(directory / "multimodal.json")
        checks["sensors"] = sensors(directory, samples, duration)
        count = (len(rows) - 1) // (10 * spec["control_hz"])
        checks["capture_count"] = len(samples) == count and all(
            frame["time_s"] == i * 10 for i, frame in enumerate(samples, 1)
        )
        checks["distinct_packets"] = all(
            len({frame[key]["path"] if key else frame["rgb"] for frame in samples})
            == count
            for key in ("thermal", "audio", None)
        )
    return {
        "ready": all(checks.values()),
        "checks": checks,
        "task": name,
        "scene": Path(spec["scene"]).parent.name,
        "near_miss_failed_checks": failed,
        "definition": digest,
        "dataset": revision,
        "path": str(path.resolve()),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "rtf": trace["rtf"],
        "sim_s": duration,
        "result": valid,
    }


ROOMS = tuple(f"kitchen_{n:02}" for n in range(1, 6))


def scene_id(value):
    if value.isdigit() and 1 <= int(value) <= len(ROOMS):
        return ROOMS[int(value) - 1]
    if value not in ROOMS:
        raise argparse.ArgumentTypeError("Expected kitchen_01 through kitchen_05")
    return value


def report(folders, base=None, scene=None):
    all_specs = catalog()
    if scene is not None:
        scene = scene_id(scene)
        specs = {
            name: s
            for name, s in all_specs.items()
            if s["scene"] == f"scenes/{scene}/scene.usda"
        }
    else:
        specs = all_specs
    summary = check(specs)
    expected = {room: 10 for room in ([scene] if scene else ROOMS)}
    if "scenes" in summary and summary["scenes"] != expected:
        raise ValueError(
            f"Incomplete task catalog: expected {expected}, found {summary['scenes']}"
        )
    definitions = summary["definitions"]
    table = {}
    attempts = []
    for source in folders:
        if not (source / "resets.json").exists():
            raise ValueError(source)
        for name, status in load(source / "resets.json").items():
            if name not in all_specs:
                raise ValueError(f"{source}: unknown task {name}")
            if name not in specs:
                continue
            tested = status.get("fixture")
            if tested is None:
                # A failed integrated cut writes its trace before Kit exits.
                # A plain reset has no such trace and is not a fixture attempt.
                trace = (
                    source / status.get("folder", name) / "guide" / "integrated.json"
                )
                if name != "split_zucchini" or not trace.exists():
                    continue
                tested = {"success": False}
            attempts.append(
                {
                    "source": source.name,
                    "task": name,
                    "success": bool(tested.get("success") and status["ok"]),
                }
            )
            if not attempts[-1]["success"]:
                table.pop(name, None)
                continue
            item = qualify(name, source, specs[name], definitions[name])
            if base is not None:
                item["path"] = os.path.relpath(item["path"], base)
            table[name] = item
    passed = {k for k, v in table.items() if v["ready"]}
    pins = {v["dataset"] for v in table.values()}
    return {
        "ready": len(passed) == len(specs) and len(pins) == 1,
        "scene": scene,
        "scenes": summary.get("scenes", {}),
        "task_ids": summary.get("task_ids", {}),
        "expected": len(specs),
        "source_count": len(pins),
        "count": len(passed),
        "unqualified": sorted(set(specs) - passed),
        "tasks": table,
        "attempts": attempts,
        "scope": "Privileged physical feasibility. Autonomous performance and paced clocks are separate.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--scene",
        type=scene_id,
        metavar="kitchen_02",
        help="Require ten tasks for one kitchen. Default: all five kitchens and fifty tasks.",
    )
    args = p.parse_args()
    result = report(args.runs, args.out.parent, args.scene)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(result["count"], "qualified", result["unqualified"], "unqualified")
    if not result["ready"]:
        raise SystemExit(1)
