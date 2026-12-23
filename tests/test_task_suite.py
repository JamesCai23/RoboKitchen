"""CPU adversarial controls. The Isaac probes are separate physical evidence."""

import runpy
from copy import deepcopy
from importlib import import_module
from pathlib import Path

import pytest

from robokitchen.harness.suite import check, digest, validate
from robokitchen.harness.workspace import catalog, prepare
from robokitchen.tasks import robot_goals

ROOT = Path(__file__).parents[1]
NEW = runpy.run_path(str(ROOT / "tools/new_task.py"))["create"]
MISS = runpy.run_path(str(ROOT / "tools/qualify_tasks.py"))["near_miss"]
TASKS = catalog()
KITCHEN_01 = [
    name
    for name, spec in TASKS.items()
    if spec["scene"] == "scenes/kitchen_01/scene.usda"
]


def test_registry():
    summary = check(TASKS)
    assert summary["count"] >= 10
    for cat, minimum in {"pick_place": 1, "prep": 3, "cook": 4, "cleanup": 2}.items():
        assert summary["categories"][cat] >= minimum
    assert len(set(summary["definitions"].values())) == len(TASKS)


@pytest.mark.parametrize("name", list(TASKS))
def test_reference_workspace(name, tmp_path):
    spec = TASKS[name]
    validate(name, spec)
    public = tmp_path / "public"
    public.mkdir()
    files = prepare(
        public,
        spec,
        [],
        {
            "instruction": "recipe",
            "reference": None,
            "timing": "realtime",
            "timeout": 300,
        },
    )
    assert list(files) == ["reference/recipe.txt"]
    assert (public / "reference/recipe.txt").read_text() == spec["recipe"].strip()
    assert not (public / "robot.yaml").exists()
    for path in public.rglob("*"):
        if path.is_file():
            assert not any(
                token in path.read_text()
                for token in [
                    "pan_input_W",
                    "pan_J",
                    "set_device",
                    "env.live",
                    "definition_sha256",
                    "robot_goals",
                    "station_goals",
                    "station_fixtures",
                    "check(spec",
                    "apply_force",
                    "max_char",
                    "stagger_s",
                ]
            )


def test_factory(tmp_path):
    base = deepcopy(TASKS["pick_zucchini"])
    with pytest.raises(ValueError, match="Duplicate"):
        NEW("clone", base, tmp_path)
    base["instruction"] = "Lift and place it precisely 10 cm right of center."
    base["goal"]["targets_m"]["green"] = [0.1, -0.07]
    assert NEW("precise", base, tmp_path) == digest(base)
    with pytest.raises(FileExistsError):
        NEW("precise", base, tmp_path)
    for bad in ["../overwrite", "42", "robot/state"]:
        with pytest.raises(ValueError):
            NEW(bad, base, tmp_path)
    for bad in [
        {"scene": "../r"},
        {"timeout_s": 0},
        {"max_steps": -1},
        {"api": "joint"},
        {"heading_rad": float("nan")},
    ]:
        with pytest.raises(ValueError):
            NEW("wrong", dict(base, **bad), tmp_path)
    assert not (tmp_path / "wrong").exists()
    with pytest.raises(ValueError, match="overlap"):
        changed = deepcopy(base)
        changed["food"]["green"]["xy_m"] = [0.01, -0.068]
        validate("overlap", changed)


def test_station_factory_selects_the_bound_evaluator(tmp_path):
    from robokitchen.tasks import station_goals

    base = deepcopy(TASKS["stage_pepper"])
    with pytest.raises(ValueError, match="Duplicate"):
        NEW("repeat", base, tmp_path)
    with pytest.raises(ValueError, match="different rooms"):
        NEW("mismatch", base, tmp_path, scene="kitchen_03")
    base["goal"]["lift_m"] = 0.12
    base["instruction"] = (
        "Lift the raw pepper at least 12 cm and release it flat at the pass."
    )
    expected = digest(base)
    del base["scene"]
    assert NEW("higher", base, tmp_path, scene="kitchen_04") == expected
    module = runpy.run_path(str(tmp_path / "higher/evaluator.py"))
    assert module["measure"] is station_goals.measure
    assert module["score"] is station_goals.score


def initial(spec):
    row = {
        "pieces": {},
        "water_ml": {"supplied": 62, "volume": 44, "overflow": 0, "missed": 0},
        "flow_ml_s": 65,
        "drain": 1.0,
        "burner_W": [0.0] * 4,
        "pan_C": {"skillet": 22, "wok": 22},
        "pan_input_W": {"skillet": 0.0, "wok": 0.0},
        "splits": 0,
    }
    for key, part in spec.get("food", {}).items():
        row["pieces"][key] = {
            "kind": part["kind"],
            "height_m": 0.947,
            "local": {"board": [*part["xy_m"], 0.037]},
            "support": ["board"],
            "released": True,
            "upright": 1.0,
            "mean_C": 22.0,
            "brown": 0.0,
            "max_char": 0.0,
            "soft": 0.0,
        }
    return row


def solved(name, s):
    n = s["hold_ticks"]
    if name == "close_fridge":
        a = {
            "angle_deg": 17.0,
            "freezer_deg": 22.0,
            "hand_clearance_m": 0.4,
            "door_contacts": [],
        }
        return [a] + [dict(a, angle_deg=0.1, freezer_deg=0.1)] * n
    if name == "split_zucchini":
        sides = {
            "pan_mushroom": {"support_N": 0.1},
            "pan_zucchini": {"support_N": 0.15},
        }
        split = {
            "children": ["l", "r"],
            "source": "prep_slice",
            "inventory_error": 0,
            "work_J": 0.1,
        }
        a = {
            "food": {"splits": [], "pieces": dict(sides, prep_slice={"grams": 14.0})},
            "on_board": [],
            "knife_clear": True,
        }
        b = {
            "food": {
                "splits": [split],
                "pieces": dict(sides, l={"grams": 7}, r={"grams": 7}),
            },
            "on_board": [[0.02, 0, 0.04], [-0.02, 0, 0.04]],
            "knife_clear": True,
        }
        return [a] + [b] * n
    a = initial(s)
    g = s["goal"]
    z = deepcopy(a)
    rows = [a]
    if g["type"] == "faucet":
        z["flow_ml_s"] = 0.0
        z["water_ml"]["volume"] = 12
        for p in z["pieces"].values():
            p.update(support=["bowl"], local={"bowl": [0, 0, 0.014]})
    elif g["type"] == "preheat":
        rows.append(dict(a, pan_C={"skillet": 70, "wok": 41}))
        z["pan_C"] = {"skillet": 102, "wok": 66}
    elif g["type"] == "board":
        airborne = deepcopy(a)
        for key, target in g["targets_m"].items():
            airborne["pieces"][key].update(height_m=1.025, support=[])
            z["pieces"][key]["local"]["board"] = [*target, 0.037]
        rows.append(airborne)
    elif g["type"] == "cook":
        food = deepcopy(a)
        food["burner_W"][0] = 1100
        for key, target in g["targets"].items():
            pan = target["support"]
            food["pan_input_W"][pan] = 580
            food["pan_C"][pan] = sum(g["entry_C"][pan]) / 2
            p = food["pieces"][key]
            p.update(
                support=[pan],
                local={pan: [0, 0, 0.012]},
                mean_C=target["mean_C"] + 3,
                soft=target["soft"] + 0.01,
                brown=target["brown"] + 0.005,
            )
            z["pieces"][key] = dict(
                p, support=["bowl"], local={"bowl": [0.02, 0, 0.015]}
            )
            if "stagger_s" in g and key == "green":
                rows.extend([deepcopy(food)] * 300)
        rows.extend([food] * 650)
        rows.extend([dict(food, burner_W=[0.0] * 4)] * 41)
    return rows + [z] * n


# The independent kitchens use a different evidence schema in test_station_goals.
@pytest.mark.parametrize("name", KITCHEN_01)
def test_positive_negative_near_miss(name):
    spec = TASKS[name]
    score = import_module("robokitchen.tasks." + name + ".evaluator").score
    rows = solved(name, spec)
    assert score(spec, rows)["success"]
    assert not score(spec, [rows[0]] * (spec["hold_ticks"] + 1))["success"]
    assert not score(spec, MISS(name, spec, rows))["success"]
    if spec["category"] == "cook":
        assert not score(spec, [rows[0]] + rows[-spec["hold_ticks"] :])["success"]
        with pytest.raises(ValueError, match="reset"):
            score(spec, [dict(rows[0], pan_C={"skillet": 150, "wok": 22})] + rows[1:])
        altered = deepcopy(rows)
        altered[-1]["burner_W"][0] = 1100
        assert not score(spec, altered)["success"]


def test_cooking_order_and_two_pan_deadline():
    s = TASKS["mixed_skillet"]
    rows = solved("mixed_skillet", s)
    outcome = robot_goals.score(s, [rows[0]] + rows[301:])
    assert not outcome["checks"]["order"]
    s = TASKS["two_pan_finish"]
    rows = solved("two_pan_finish", s)
    early = deepcopy(rows[-1])
    early["pieces"]["green"] = deepcopy(rows[-21]["pieces"]["green"])
    outcome = robot_goals.score(s, rows[:-20] + [early] * 420 + rows[-20:])
    assert not outcome["checks"]["together"]
    assert not outcome["success"]


def test_ordered_multimodal_evidence(tmp_path):
    import wave

    import numpy as np
    from PIL import Image

    sensors = runpy.run_path(str(ROOT / "tools/qualify_tasks.py"))["sensors"]
    Image.new("RGB", (8, 8)).save(tmp_path / "rgb.jpg")
    Image.new("RGB", (2, 2)).save(tmp_path / "preview.png")
    Image.fromarray(np.full((2, 2), 29600, np.uint16)).save(tmp_path / "kelvin.png")
    with wave.open(str(tmp_path / "stereo.wav"), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", ""))
        f.writeframes(bytes(4800 * 4))
    frames = [
        {
            "time_s": t,
            "rgb": "rgb.jpg",
            "width": 8,
            "height": 8,
            "thermal": {
                "time_s": t,
                "path": "kelvin.png",
                "preview": "preview.png",
                "valid_pixels": 4,
                "stride": 4,
                "scale_K": 0.01,
                "invalid": 0,
            },
            "audio": {
                "start_s": t - 0.1,
                "end_s": t,
                "gap_s": 0,
                "available": True,
                "channels": 2,
                "sample_rate_hz": 48000,
                "path": "stereo.wav",
            },
        }
        for t in (0.1, 0.2)
    ]
    assert sensors(tmp_path, frames, 0.2)
    assert not sensors(tmp_path, frames[::-1], 0.2)
    assert not sensors(tmp_path, frames, 0.19)
    frames[0]["thermal"]["valid_pixels"] = 3
    assert not sensors(tmp_path, frames, 0.2)
    frames[0]["thermal"]["valid_pixels"] = 4
    frames[1]["audio"]["end_s"] = 0.3
    assert not sensors(tmp_path, frames, 0.2)
