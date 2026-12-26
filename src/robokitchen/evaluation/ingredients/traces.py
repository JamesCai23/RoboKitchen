"""Re-score logged episodes and independently replay the food heat balance."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import wavfile

from robokitchen import data
from robokitchen.behaviors.appliances.galley import Batch
from robokitchen.harness.suite import digest
from robokitchen.tasks import identifier, load_evaluator

from .cooklab import audio_features, max_rise


def load(p):
    return json.loads(p.read_bytes(), parse_constant=invalid_number)


def invalid_number(token):
    raise ValueError(f"Invalid numeric value {token}")


def replay(profile, rows, hz):
    """Condition on *measured* pot temperatures and supports, not a desired recipe."""
    food = Batch(profile)
    keys = {
        "core_C": "core",
        "surface_C": "surface",
        "moisture_g": "water_g",
        "dwell_s": "seconds",
        "brown": "brown",
        "char": "char",
        "soft": "soft",
    }
    error = dict.fromkeys(keys, 0.0)
    loss = 0.0
    for i, r in enumerate(rows):
        if i:
            previous = rows[i - 1]
            heat = previous["pan_C"] if r["on"] else None
            wet = bool(r["on"] and previous["water_g"] > 0)
            loss += 0.042 * (food.surface - 22) / hz
            food.advance(1 / hz, heat, wet)
        for key, attribute in keys.items():
            diff = abs(r[key] - getattr(food, attribute))
            if not math.isfinite(diff):
                raise ValueError(f"Invalid {key} at sample {i}")
            error[key] = max(error[key], diff)
    latent = 2257 * (profile["grams"] * profile["water"] - food.water_g)
    stored = (
        profile["grams"]
        * profile["cp_J_gK"]
        * (0.62 * (food.core - 22) + 0.38 * (food.surface - 22))
    )
    residual = food.received - stored - loss - latent
    return {
        "max_abs_errors": error,
        "energy_residual_J": residual,
        "consistent": max(error.values()) < 1e-6 and abs(residual) < 1e-6,
    }


def check_series(rows):
    """Check irreversible processes for a single, uncut portion."""
    for key in ("soft", "brown", "char", "max_char"):
        if key not in rows[0]:
            continue
        x = np.array([r[key] for r in rows])
        if (
            not np.isfinite(x).all()
            or x.min() < -1e-6
            or x.max() > 1 + 1e-6
            or np.any(np.diff(x) < -1e-6)
        ):
            raise ValueError(f"Invalid {key} evolution")
    key = "core_C" if "core_C" in rows[0] else "mean_C"
    t = np.array([x[key] for x in rows])
    if not np.isfinite(t).all():
        raise ValueError(f"Non-finite {key}")
    return {
        "temperature": key,
        "peak_C": float(t.max()),
        "end_C": float(t[-1]),
        "brown": rows[-1]["brown"],
        "soft": rows[-1]["soft"],
    }


def inside(folder, relative):
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Invalid evidence path")
    return path


def samples(folder, end):
    views = (
        load(folder / "multimodal.json")
        if (folder / "multimodal.json").is_file()
        else []
    )
    results = []
    previous = 0.0
    for v in [*views, end]:
        t = v["time_s"]
        thermal = v["thermal"]
        if t < previous or abs(thermal["time_s"] - t) > 1e-5:
            raise ValueError("Sensor clock mismatch")
        with Image.open(inside(folder, v["rgb"])) as image:
            image.load()
            if image.size != (v["width"], v["height"]):
                raise ValueError("Bad RGB capture")
        with Image.open(inside(folder, thermal["path"])) as im:
            raw = np.asarray(im)
        pixels = raw[raw != thermal["invalid"]]
        if len(pixels) != thermal["valid_pixels"]:
            raise ValueError("Thermal coverage mismatch")
        result = {
            "t_s": t,
            "valid_pixels": len(pixels),
            "visible_peak_C": None,
            "audio": None,
        }
        if len(pixels):
            result["visible_peak_C"] = float(pixels.max() * thermal["scale_K"] - 273.15)
        audio = v["audio"]
        if audio["available"]:
            rate, x = wavfile.read(inside(folder, audio["path"]))
            if (
                x.ndim != 2
                or x.shape[1] != 2
                or rate != audio["sample_rate_hz"]
                or abs(audio["end_s"] - t) > 1.0e-5
                or abs(audio["start_s"] - previous - audio["gap_s"]) > 1.0e-4
                or abs(len(x) / rate - (t - audio["start_s"])) > 1.0e-4
            ):
                raise ValueError("Invalid stereo window")
            result["audio"] = dict(**audio_features(x, rate), gap_s=audio["gap_s"])
        previous = t
        results.append(result)
    return results


def analyze(name, spec, folder):
    guided = name == "split_zucchini"
    record = load(folder / ("guide/integrated.json" if guided else "fixture.json"))
    rows = record["rows"]
    scorer = load_evaluator(name)
    hz = spec["control_hz"]
    result = {
        "goal": bool(scorer.score(spec, rows)["success"]),
        "duration_s": (len(rows) - 1) / hz,
        "evidence": folder.as_posix(),
        "mode": record["mode"],
    }
    if guided:
        split = rows[-1]["food"]["splits"]
        if split:
            result["cut_inventory_error"] = float(split[0]["inventory_error"])
    if spec["category"] != "cook":
        return result
    if abs(record["view"]["time_s"] - result["duration_s"]) > 1e-4:
        raise ValueError(f"{name} episode duration mismatch")
    result["observations"] = samples(folder, record["view"])
    warnings = []
    if not all(o["valid_pixels"] for o in result["observations"]):
        warnings.append("missing_thermal_coverage")
    audio = [o["audio"] for o in result["observations"] if o["audio"]]
    result["silent_windows"] = sum(x["rms"] == 0 for x in audio)
    if len(audio) != len(result["observations"]):
        warnings.append("missing_audio")
    if audio and all(x["rms"] == 0 for x in audio):
        warnings.append("silent_observations")
    if spec.get("portion"):
        kind = spec["portion"]
        profile = load(data.asset_path(f"assets/portions/{kind}/properties.json"))
        result["replay"] = replay(profile, rows, hz)
        result["pieces"] = {kind: check_series(rows)}
        last = rows[-1]
        loss = rows[0]["moisture_g"] - last["moisture_g"]
        result["food_loss_g"] = loss
        result["portion_g"] = profile["grams"]
        result["peak_surface_C"] = max(r["surface_C"] for r in rows)
        result["max_core_20s_rise_C"] = max_rise(
            np.arange(len(rows)) / hz, [r["core_C"] for r in rows], hz
        )
        result["pan_balance_error_g"] = (
            rows[0]["water_g"] - last["water_g"] - last["steam_g"] - last["spilled_g"]
        )
        if abs(result["pan_balance_error_g"]) > 1.0e-6 or loss < -1.0e-6:
            raise ValueError(f"{name} inconsistent water balance")
        if spec["goal"]["method"] == "sweat" and loss <= 1.0e-8:
            warnings.append("no_food_moisture_loss")
        if not result["replay"]["consistent"]:
            warnings.append("food_replay_diverged")
    else:
        result["pieces"] = {
            k: dict(kind=v["kind"], **check_series([r["pieces"][k] for r in rows]))
            for k, v in spec["food"].items()
        }
    result["review"] = warnings
    return result


def inspect(roots, specs):
    """Accept suite roots, including the numbered launch parts made by tasks --probe."""
    assets = data.verify()
    attempts = {}
    for root in roots:
        suite = load(root / "suite.json")
        pin = suite["assets"]
        match = (
            pin["candidate_sha256"] == data.MANIFEST
            if "candidate_sha256" in pin
            else pin.get("revision") == assets["revision"]
        )
        if not match:
            raise ValueError(f"Dataset mismatch at {root}")
        for name, key in suite["definitions"].items():
            spec = specs[name]
            if "task_ids" in suite and suite["task_ids"].get(name) != identifier(name):
                raise ValueError(f"{name} task ID mismatch")
            if digest(spec) != key:
                raise ValueError(f"{name} task definition mismatch")
            entry = Path(name)
            if not (root / name).is_dir():
                entry = Path(load(root / "resets.json")[name]["folder"])
            folder = root / entry
            if not folder.resolve().is_relative_to(root.resolve()):
                raise ValueError("Invalid probe folder")
            attempts.setdefault(name, []).append(analyze(name, spec, folder))
    return attempts
