"""Rescore private goal measurements and report timing as a separate dimension."""

import json

import numpy as np

from robokitchen.tasks import identifier, load_evaluator

from .suite import digest
from .workspace import catalog


def evaluate(folder):
    record = json.loads((folder / "robot.json").read_text())
    name = record["task"]
    spec = catalog()[name]
    if "task_id" in record and record["task_id"] != identifier(name):
        raise ValueError("Recorded task ID and name disagree")
    if "definition_sha256" in record and record["definition_sha256"] != digest(spec):
        raise ValueError("The task definition changed after recording")
    rows = record["rows"]
    if record["scene"] != spec["scene"] or record["timing"] not in (
        "offline",
        "latency",
        "realtime",
    ):
        raise ValueError("Invalid episode metadata")
    hz = spec["control_hz"]
    wall = np.array([r["wall_s"] for r in rows])
    steps = sum(r["action"] is not None for r in rows)
    if (
        len(rows) <= spec["hold_ticks"]
        or wall[0] != 0
        or not np.all(np.isfinite(wall))
        or np.any(np.diff(wall) <= 0)
        or steps != record["steps"]
        or steps > spec["max_steps"]
        or any(r["tick"] != i for i, r in enumerate(rows))
        or any(r["action"] is not None for r in rows[-spec["hold_ticks"] :])
    ):
        raise ValueError("Invalid clock or action trace")
    sim = (len(rows) - 1) / hz
    lag = np.maximum(wall[1:] - np.arange(1, len(wall)) / hz, 0)
    rtf = sim / wall[-1]
    real = record["timing"] == "realtime"
    calls = record["calls"]
    camera = [r for r in calls if "camera" in r]
    result = load_evaluator(name).score(spec, rows)
    result.update(
        task=name,
        task_id=identifier(name),
        backend=record["backend"],
        status=record["status"],
        startup_s=record.get("startup_s"),
        control_hz=hz,
        observation_hz=round(len(camera) / wall[-1], 3),
        intervals_over_period=int(np.sum(np.diff(wall) > 1 / hz)),
        steps=steps,
        calls=len(calls),
        observations=len(camera),
        timing=record["timing"],
        wall_s=round(wall[-1], 4),
        sim_s=sim,
        rtf=round(rtf, 5),
        peak_lag_ms=round(float(lag.max()) * 1000, 2) if real else None,
        mean_lag_ms=round(float(lag.mean()) * 1000, 2) if real else None,
        clock_valid=bool(0.98 <= rtf <= 1.02 and lag.max() < 0.5 and lag.mean() < 0.25)
        if real
        else None,
    )
    result["success"] = bool(result["success"] and record["status"] == "done")
    (folder / "evaluation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result
