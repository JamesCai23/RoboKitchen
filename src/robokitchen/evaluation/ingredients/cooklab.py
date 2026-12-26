"""Read CookLab flip records locally. One physical event per run and flip.

The first hub is hub_0 in movie paths and hub1 in formation CSVs. No hidden
label or post-flip signal is used as input to a robot or the cooking solver.
"""

import csv
import io
import json
import re
import warnings
from collections import defaultdict
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.io import wavfile


def interpolate(samples, targets):
    """Exact probe samples or a bracket at most two seconds wide."""
    targets = np.asarray(targets, dtype=float)
    t, y = np.asarray(samples, dtype=float).T
    if not len(t) or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Expected strictly increasing probe timestamps")
    i = np.searchsorted(t, targets)
    lo, hi = np.maximum(i - 1, 0), np.minimum(i, len(t) - 1)
    valid = (
        (targets >= t[0])
        & (targets <= t[-1])
        & ((targets == t[hi]) | (t[hi] - t[lo] <= 2))
    )
    return np.where(valid, np.interp(targets, t, y), np.nan)


def max_rise(times, temperatures, hz=1):
    """Peak change across an uninterrupted twenty seconds, with no gap filling."""
    t, y = np.asarray(times, dtype=float), np.asarray(temperatures, dtype=float)
    ticks = 20 * hz
    if t.shape != y.shape or t.ndim != 1 or hz <= 0:
        raise ValueError("Invalid temperature series")
    if len(y) <= ticks:
        return None
    invalid = (
        ~np.isfinite(y[1:])
        | ~np.isfinite(y[:-1])
        | ~np.isclose(np.diff(t), 1 / hz, atol=1.0e-5)
    )
    prefix = np.r_[0, invalid.cumsum()]
    valid = prefix[ticks:] == prefix[:-ticks]
    changes = (y[ticks:] - y[:-ticks])[valid]
    return float(changes.max()) if len(changes) else None


def probe_summary(archive, name):
    prefix = f"{name}/annotations/"

    def lines(path):
        return csv.DictReader(io.StringIO(archive.read(prefix + path).decode()))

    times = np.array(
        [float(r["time"]) for r in lines(f"internal_temperature_{name}_hub1.csv")]
    )
    raw = defaultdict(list)
    for v in lines("probes.csv"):
        raw[v["topic"]].append((float(v["time_seconds"]), float(v["temperature_C"])))
    if len(raw) != 2:
        raise ValueError(f"{name} needs two independent probe channels")
    a, b = (interpolate(sorted(x), times) for x in raw.values())
    valid = np.isfinite(a) & np.isfinite(b)
    gaps = abs(a[valid] - b[valid])
    return {
        "eligible": len(times),
        "paired": len(gaps),
        "max_20s_rise_C": max_rise(times, (a + b) / 2),
        "median_gap_C": float(np.median(gaps)) if len(gaps) else None,
        "p90_gap_C": float(np.quantile(gaps, 0.90)) if len(gaps) else None,
    }


def audio_features(samples, rate):
    """Return descriptive features only. Recording gain is not calibrated."""
    if rate <= 0 or samples.ndim not in (1, 2) or len(samples) < 2:
        raise ValueError("Invalid audio")
    y = samples.astype(np.float64)
    if samples.dtype.kind == "i":
        y /= 2 ** (8 * samples.dtype.itemsize - 1)
    elif samples.dtype.kind != "f":
        raise ValueError("Expected signed PCM or float audio")
    if not np.isfinite(y).all():
        raise ValueError("Non-finite waveform")
    y -= y.mean(axis=0)
    return {
        "seconds": len(y) / rate,
        "rms": float(np.sqrt((y * y).mean())),
        "high_frequency_proxy": float(np.sqrt((np.diff(y, axis=0) ** 2).mean())),
    }


def frame(archive, path):
    with Image.open(io.BytesIO(archive.read(path))) as im:
        return np.asarray(im)


def masked_temperature(grid, mask):
    if grid.ndim != 2 or grid.shape != mask.shape:
        raise ValueError("Thermal grid and pan mask disagree")
    valid = (mask > 0) & np.isfinite(grid)
    if not valid.any():
        raise ValueError("Empty thermal mask")
    return float(grid[valid].mean(dtype=np.float64))


def flip(archive, r):
    """Inspect pre/post channels separately. Mask refers to the whole pan."""
    before, after = r["input_rgb"][-1], r["target_rgb"]
    if not (
        r["input_start"]
        <= before["source_s"]
        <= r["input_end"]
        <= r["flip_start"]
        < r["flip_end"]
        <= after["source_s"]
    ):
        raise ValueError(f"Bad temporal order in {r['pair_id']}")
    features = {
        "event": r["event_key"],
        "start_s": r["flip_start"],
        "end_s": r["flip_end"],
    }
    for key, img in (("before", before), ("after", after)):
        rgb = frame(archive, img["path"])
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected RGB")
        features[key + "_frame_rgb"] = rgb.mean(axis=(0, 1)).round(3).tolist()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Chunk .* not understood.*",
            category=wavfile.WavFileWarning,
        )
        hz, samples = wavfile.read(io.BytesIO(archive.read(r["audio"])))
    stats = audio_features(samples, hz)
    if abs(stats["seconds"] - (r["input_end"] - r["input_start"])) > 0.05:
        raise ValueError(f"Audio window length in {r['pair_id']}")
    features.update(audio=stats, before_pan_C=None, after_pan_C=None)
    if r["temperature_eligible"]:
        for key, side in (("before", "input_thermal"), ("after", "target_thermal")):
            source = r[side]
            if (key == "before" and source["source_s"] >= r["flip_start"]) or (
                key == "after" and source["source_s"] < r["flip_end"]
            ):
                raise ValueError(f"Thermal clock in {r['pair_id']}")
            features[key + "_pan_C"] = masked_temperature(
                frame(archive, source["path"]), frame(archive, source["mask"])
            )
    return features


def side_summary(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    values = np.array(
        [
            [
                float(r[k] or "nan")
                for k in (
                    "visible",
                    "hidden",
                    "visible_confidence",
                    "hidden_confidence",
                )
            ]
            for r in rows
        ]
    )
    paired = values[np.isfinite(values).all(axis=1), :2]
    if not len(paired):
        return {"n": 0, "mean_gap": None, "max_gap": None}
    if paired.min() < 0 or paired.max() > 6.00001:
        raise ValueError(f"Out-of-scale label in {path}")
    gap = np.abs(paired[:, 0] - paired[:, 1])
    return {"n": len(gap), "mean_gap": float(gap.mean()), "max_gap": float(gap.max())}


def inspect(root, split, foods=("steak", "mushroom")):
    if split not in ("train", "validation"):
        raise ValueError("Reserve test data for final evaluation")
    protocol = root / "protocols"
    tasks = json.loads((protocol / "tasks.json").read_bytes())
    probes = {
        x["run_id"]
        for x in tasks["signal_targets/internal_temperature"]["records"]
        if x["split"] == split and x["view_id"] == x["run_id"] + "_hub1"
    }
    groups = defaultdict(list)
    seen = set()
    with (root / "sequences.csv").open() as f:
        index = {r["run_id"]: (r["split"], r["food"]) for r in csv.DictReader(f)}
    for rec in json.loads((protocol / "pairs.json").read_bytes())["records"]:
        if rec["hub"] != 0 or rec["food"] not in foods or rec["split"] != split:
            continue
        name = rec["run_id"]
        if (
            not re.fullmatch("[a-z0-9_]+", name)
            or index[name] != (split, rec["food"])
            or rec["event_key"] in seen
        ):
            raise ValueError(f"Invalid split or duplicate flip in {name}")
        seen.add(rec["event_key"])
        groups[name].append(rec)
    if not groups:
        raise ValueError("No matching flip records")
    runs = {}
    for name, events in sorted(groups.items()):
        surface = side_summary(protocol / "formation" / f"{name}_hub1.csv")
        with ZipFile(root / "sequences" / f"{name}.zip") as z:
            runs[name] = {
                "food": index[name][1],
                "surfaces": surface,
                "probes": probe_summary(z, name) if name in probes else None,
                "flips": [flip(z, x) for x in events],
            }
    gaps = [
        v["probes"]["median_gap_C"]
        for v in runs.values()
        if v["probes"] and v["probes"]["paired"]
    ]
    return {
        "split": split,
        "recordings": len(runs),
        "flips": len(seen),
        "thermal_pairs": sum(
            f["before_pan_C"] is not None for r in runs.values() for f in r["flips"]
        ),
        "paired_probe_runs": len(gaps),
        "median_run_probe_gap_C": float(np.median(gaps)) if gaps else None,
        "runs": runs,
    }
