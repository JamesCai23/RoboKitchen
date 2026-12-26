"""Data-only task contracts, usable without Kit or any credentials."""

import json
import math
import re
from collections import Counter
from hashlib import sha256

from robokitchen.tasks import identifier, load_evaluator, task_name

CATEGORIES = ("pick_place", "prep", "cook", "cleanup")
ROOM = "scenes/kitchen_01/scene.usda"
STATIONS = tuple(f"kitchen_{i:02}" for i in range(2, 11))
SCENES = {ROOM} | {f"scenes/{room}/scene.usda" for room in STATIONS}


def digest(spec):
    return sha256(
        json.dumps(
            spec, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def validate(name, spec):
    def require(test, why):
        if not test:
            raise ValueError(f"{name}: {why}")

    def number(x):
        return type(x) in (int, float) and math.isfinite(x)

    def bounds(v, d):
        return (
            isinstance(v, list)
            and len(v) == len(d)
            and all(number(x) and abs(x) <= limit for x, limit in zip(v, d))
        )

    if re.fullmatch("[0-9]{2}/[0-9]{2}", name):
        require(
            spec.get("scene") == f"scenes/kitchen_{name[:2]}/scene.usda",
            "wrong scene for task ID",
        )
        name = task_name(name)
    require(re.fullmatch("[a-z][a-z0-9_]*", name), "invalid task id")
    allowed = {
        "scene",
        "category",
        "instruction",
        "recipe",
        "parking_m",
        "heading_rad",
        "food",
        "hold_ticks",
        "control_hz",
        "max_steps",
        "max_calls",
        "timeout_s",
        "opening_deg",
        "closed_deg",
        "withdraw_m",
        "freezer_deg",
        "running_tap",
        "min_fraction",
        "goal",
    }
    station = spec.get("scene") != ROOM
    if station:
        allowed = {
            "scene",
            "category",
            "instruction",
            "recipe",
            "parking_m",
            "heading_rad",
            "control_hz",
            "hold_ticks",
            "max_steps",
            "max_calls",
            "timeout_s",
            "goal",
            "portion",
            "portions",
            "liquid_ml",
            "watch",
        }
    require(not (spec.keys() - allowed), "unknown episode fields")
    require(
        type(spec.get("timeout_s", 300)) is int
        and 1 <= spec.get("timeout_s", 300) <= 3600,
        "invalid wall budget",
    )
    require(spec.get("scene") in SCENES, "unsupported room")
    require(spec["category"] in CATEGORIES, "invalid category")
    for key in ["instruction", "recipe"]:
        require(isinstance(spec.get(key), str) and spec[key].strip(), key)
    require(
        bounds(spec["parking_m"], [4.45 if station else 1.85, 4.45, 0])
        and number(spec.get("heading_rad", 0)),
        "invalid base pose",
    )
    require(
        spec["control_hz"] == 20
        and all(
            type(spec[k]) is int and spec[k] > 0
            for k in ("max_steps", "hold_ticks", "max_calls")
        ),
        "invalid budgets",
    )
    require(2 <= spec["hold_ticks"] <= spec["max_steps"] <= 36000, "invalid window")
    if station and "portions" in spec:
        from robokitchen.behaviors.appliances.portions import validate_portions

        require("portion" not in spec, "mixed portion resets")
        validate_portions(spec["portions"])
    if spec.get("goal", {}).get("type") == "batch":
        from robokitchen.tasks.batch import validate

        validate(spec, require)
        return digest(spec)
    if station:
        from robokitchen.tasks.station_goals import validate

        validate(spec, require)
        return digest(spec)
    food = spec.get("food", {})
    seen = []
    for key, part in food.items():
        require(
            re.fullmatch("[a-z][a-z0-9_]*", key)
            and (
                key
                in {
                    "prep_slice",
                    "pan_zucchini",
                    "pan_mushroom",
                    "green",
                    "guard",
                    "cap",
                }
                or key.startswith("portion_")
            ),
            "unsafe food name",
        )
        support = part["support"]
        require(part["kind"] in ("mushroom", "zucchini"), "unsupported food")
        require(support in ("board", "skillet", "wok"), "unsupported support")
        xy = part["xy_m"]
        require(bounds(xy, [0.21, 0.16]), "outside board")
        if support != "board":
            require(
                math.hypot(*xy) <= {"skillet": 0.078, "wok": 0.048}[support],
                "outside flat pan area",
            )
        require(
            all(
                holder != support or math.dist(xy, other) > 0.06
                for holder, other in seen
            ),
            "initial food overlap",
        )
        seen.append((support, xy))
    goal = spec.get("goal", {})
    kind = goal.get("type")
    if name == "close_fridge":
        require(
            0 < spec["closed_deg"] < spec["opening_deg"] <= 100
            and spec["closed_deg"] < spec["freezer_deg"] <= 100
            and spec["withdraw_m"] > 0,
            "door bounds",
        )
    elif name == "split_zucchini":
        require(
            0.35 <= spec["min_fraction"] < 0.5
            and food["prep_slice"]["support"] == "board"
            and food["prep_slice"]["kind"] == "zucchini",
            "cut target",
        )
    elif kind == "board":
        targets = goal["targets_m"]
        guards = set(goal["guards"])
        require(
            set(food) == set(targets) | guards
            and not guards.intersection(targets)
            and targets
            and 0 < goal["lift_m"] <= 0.15,
            "pickup targets",
        )
        require(
            0.005 < goal["tolerance_m"] < 0.05 and 0 < goal["max_disturbance_m"] < 0.05,
            "tolerance",
        )
        for key, dest in targets.items():
            require(
                bounds(dest, [0.18, 0.13])
                and food[key]["support"] == "board"
                and math.dist(food[key]["xy_m"], dest) > 0.10,
                "invalid transport",
            )
        for a in targets:
            for b in guards | targets.keys():
                require(
                    a == b
                    or math.dist(targets[a], targets.get(b, food[b]["xy_m"])) > 0.065,
                    "target overlap",
                )
    elif kind == "cook":
        require(
            spec["category"] == "cook"
            and food
            and set(goal["targets"]) == set(food)
            and goal["min_input_J"] > 0,
            "one endpoint per portion",
        )
        require(
            goal["service"] == "bowl"
            and 0 < goal["min_contact_s"] < goal["deadline_s"] <= spec["timeout_s"]
            and 0 < goal["rest_s"] < 20,
            "service interval",
        )
        require(
            set(goal["entry_C"]) == {p["support"] for p in goal["targets"].values()},
            "unmatched preheat",
        )
        for k, g in goal["targets"].items():
            require(
                g["support"] in ("wok", "skillet") and food[k]["support"] == "board",
                "cookware mismatch",
            )
            lo, hi = goal["entry_C"][g["support"]]
            require(
                35 <= lo < hi <= 200 and 30 <= g["serve_C"] <= g["mean_C"],
                "invalid entry/serving window",
            )
            require(
                35 < g["mean_C"] < 105
                and 0 < g["soft"] < 1
                and 0 <= g["brown"] < g["max_brown"] <= 1
                and 0 < g["max_char"] < 1,
                "invalid cooking interval",
            )
        if "stagger_s" in goal:
            a, b = goal["stagger_s"]
            require(
                set(food) == {"cap", "green"} and 0 < a < b < goal["deadline_s"],
                "admission order",
            )
        if len(food) > 1:
            require(0 < goal["overlap_s"] < goal["deadline_s"], "overlap")
        if "wok" in goal["entry_C"]:
            require(
                goal["entry_C"]["wok"][1] < goal["wok_ceiling_C"] <= 190, "wok limit"
            )
    elif kind == "preheat":
        lo, hi = goal["range_C"]
        a, b = goal["wok_C"]
        require(
            not food
            and 35 < goal["checkpoint_C"] < a < b < lo < hi < 220
            and 0 < goal["lead_C"] < lo - 35,
            "pan limits",
        )
    elif kind == "faucet":
        require(
            0.15 <= spec["running_tap"] <= 1
            and 0 <= goal["max_flow_ml_s"] < 5
            and food
            and goal["service"] == "bowl"
            and goal["max_waste_ml"] > 0
            and goal["max_remaining_ml"] > 0,
            "water limits",
        )
    else:
        raise ValueError(f"{name}: unknown evaluator contract")
    require(
        ("running_tap" in spec) == (kind == "faucet")
        and ("opening_deg" in spec) == (name == "close_fridge")
        and "preheated_C" not in spec,
        "incompatible reset",
    )
    return digest(spec)


def check(specs):
    instructions = set()
    result = {}
    for name, spec in specs.items():
        try:
            result[name] = validate(name, spec)
            mod = load_evaluator(name)
            if not callable(mod.measure) or not callable(mod.score):
                raise ValueError("evaluator contract")
            goal = spec["instruction"].strip().casefold()
            if goal in instructions:
                raise ValueError("duplicate instruction")
            instructions.add(goal)
        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            AttributeError,
            ImportError,
        ) as exc:
            raise ValueError(f"Task contract failed for {name} ({exc})") from exc
    if not result:
        raise ValueError("Empty task selection")
    return dict(
        count=len(result),
        scenes=dict(Counter(s["scene"].split("/")[1] for s in specs.values())),
        categories=dict(Counter(s["category"] for s in specs.values())),
        definitions=result,
        task_ids={n: identifier(n) for n in result},
    )


def run(args):
    from .workspace import catalog

    specs = {
        n: d
        for n, d in catalog().items()
        if (not args.name or n == args.name)
        and (not getattr(args, "scene", None) or d["scene"].split("/")[1] == args.scene)
        and (not args.category or d["category"] == args.category)
    }
    report = check(specs)
    if args.check or args.probe:
        print(json.dumps(report, indent=2))
    else:
        for n, d in specs.items():
            print(
                "[robot]", identifier(n), d["category"], n, d["instruction"], sep="  "
            )
    if args.probe:
        from robokitchen import data
        from robokitchen.backends.isaacsim.launch import launch

        if args.probe.exists():
            raise ValueError("Use a fresh output path")
        source = data.verify()
        check_bindings(data.root(), specs)
        args.probe.mkdir(parents=True)
        (args.probe / "suite.json").write_text(
            json.dumps(dict(report, assets=source), indent=2)
        )
        verdicts = {}
        # Limit stage lifetimes per Kit process. The guide owns a separate stage.
        keys = [k for k in specs if k != "split_zucchini" and specs[k]["scene"] == ROOM]
        batches = [keys[i : i + 3] for i in range(0, len(keys), 3)]
        for scene in sorted({x["scene"] for x in specs.values()} - {ROOM}):
            tasks = [k for k in specs if specs[k]["scene"] == scene]
            batches.extend(tasks[i : i + 5] for i in range(0, len(tasks), 5))
        if "split_zucchini" in specs:
            batches.append(["split_zucchini"])
        for i, batch in enumerate(batches):
            folder = args.probe / f"part_{i:02}"
            launch("task_checks", folder, names=batch, positive=args.fixtures)
            part = json.loads((folder / "resets.json").read_text())
            for key in batch:
                item = part[key]
                if item["definition"] != report["definitions"][key] or (
                    args.fixtures and not item.get("fixture", {}).get("success")
                ):
                    item["ok"] = False
                verdicts[key] = dict(item, folder=f"{folder.name}/{key}")
            (args.probe / "resets.json").write_text(
                json.dumps(verdicts, indent=2, allow_nan=False)
            )
        if verdicts.keys() != specs.keys() or not all(
            x["ok"] for x in verdicts.values()
        ):
            raise SystemExit("Physical probe failed. Inspect resets.json")


def check_bindings(root, specs):
    """Fail before starting Kit when the robot fixtures and the dataset diverge."""
    check(specs)
    cache = {}
    for key, spec in specs.items():
        if spec["scene"] == ROOM:
            continue
        folder = (root / spec["scene"]).parent
        if folder not in cache:
            fn = json.loads((folder / "function.json").read_bytes())
            plan = json.loads((folder / "interaction.json").read_bytes())
            cache[folder] = (fn, plan)
        fn, plan = cache[folder]

        def require(test, why):
            if not test:
                raise ValueError(f"{key}: {why}")

        available = {j["joint"].split("/")[-2] for j in plan["joints"]}
        g = spec["goal"]
        require(set(spec["watch"]) <= available, "unknown physical joint")
        require(
            any(
                p == spec["parking_m"][:2] + [spec["heading_rad"]]
                for p in fn["parking"].values()
            ),
            "unregistered parking pose",
        )
        pieces = spec.get("portions", [])
        for p in pieces:
            support = p["support"]
            require(
                support in fn["stations"] or support in fn["vessels"],
                "unknown portion support",
            )
            if support in fn["vessels"]:
                require(
                    math.hypot(*p["xy_m"]) < fn["vessels"][support]["radius_m"],
                    "portion outside vessel",
                )
        kinds = {p["kind"] for p in pieces}
        if spec.get("portion"):
            kinds.add(spec["portion"])
        for kind in sorted(kinds):
            food = root / "assets/portions" / kind
            require((food / "model.usdc").is_file(), "missing portion")
            props = json.loads((food / "properties.json").read_bytes())
            require(
                0 < props["water"] <= 1
                and all(
                    props[k] > 0
                    for k in (
                        "height_m",
                        "grams",
                        "cp_J_gK",
                        "contact_W_K",
                        "internal_W_K",
                        "soft_Ks",
                        "brown_Ks",
                    )
                ),
                "invalid portion profile",
            )
        if spec.get("portion"):
            require(
                math.dist(fn["stations"]["prep"], fn["stations"]["serve"]) > 0.1,
                "no transport",
            )

        def cookware(name, dial, full_W):
            require(
                name in fn["vessels"] and dial in fn["dials"],
                "unbound cookware",
            )
            index = fn["dials"].index(dial)
            site = plan["burners"][index]
            require(site.get("vessel") == "/World/" + name, "wrong burner")
            if full_W is not None:
                require(
                    math.isclose(
                        full_W,
                        site["watts"] * (0.84 if fn["kind"] == "induction" else 0.48),
                        abs_tol=0.01,
                    ),
                    "incorrect power scale",
                )

        if "pan" in g:
            cookware(g["pan"], g["dial"], g.get("full_W"))
        if g["type"] == "batch":
            require(g["service"] in fn["stations"], "unknown service station")
            for zone, xyz in g.get("zones", {}).items():
                require(fn["stations"].get(zone) == xyz, "incorrect station position")
            for pan in g.get("pans", []):
                require(pan["dial"] in spec["watch"], "unwatched burner")
                cookware(pan["name"], pan["dial"], pan.get("full_W"))
        if g["type"] == "cold":
            require(
                g["order"] == fn.get("cold", []) + fn.get("freezer", [])
                and fn.get("stock"),
                "cold chain",
            )
        if g["type"] in {"oven", "wash"}:
            appliance = "oven" if g["type"] == "oven" else "washer"
            require(
                g["door"] == fn.get(appliance)
                and g["switch"] == fn.get(appliance + "_dial"),
                "incompatible appliance",
            )
        if "first_ml" in g:
            require(fn["tap"] in spec["watch"], "tap not instrumented")
    return len(specs)
