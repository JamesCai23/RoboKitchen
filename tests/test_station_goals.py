"""Synthetic judge traces for kitchens 02–05. Physical feasibility is tested separately."""

import runpy
from collections import Counter
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robokitchen.harness.workspace import catalog

QUALIFY = runpy.run_path(str(Path(__file__).parents[1] / "tools/qualify_tasks.py"))

STATIONS = {
    name: s
    for name, s in catalog().items()
    if s["scene"] != "scenes/kitchen_01/scene.usda"
}


def test_station_coverage():
    counts = Counter(s["scene"] for s in STATIONS.values())
    for index in range(2, 6):
        assert counts[f"scenes/kitchen_{index:02d}/scene.usda"] >= 10


def reset(spec):
    return {
        "travel": {key: 0.0 for key in spec["watch"]},
        "idle": True,
        "spill_ml": 0.0,
        "flow_ml_s": 0.0,
        "water_ml": 0.0,
        "retained_ml": 0.0,
        "drained_ml": 0.0,
        "wash_s": 0.0,
        "wash_C": 22.0,
        "oven_C": 22.0,
        "rack_C": 22.0,
        "cold_C": 4.0,
        "ice_C": -18.0,
        "stock_m": 0.0,
        "pan_C": 22.0,
        "handle_C": 22.0,
        "pan_J": 0.0,
        "on_hob": True,
        "watts": 0.0,
        "water_g": spec.get("liquid_ml", 0.0),
        "steam_g": 0.0,
        "spilled_g": 0.0,
        "extracted": 0.0,
        "on": None,
        "core_C": 22.0,
        "surface_C": 22.0,
        "moisture_g": 20.0,
        "soft": 0.0,
        "brown": 0.0,
        "char": 0.0,
        "dwell_s": 0.0,
        "error_m": 0.30,
        "xyz_m": [0.30, 0.0, 0.94],
        "supported": True,
        "flat": True,
    }


def solved(spec):
    """Represent each plateau as a run of identical observations at 20 Hz."""
    goal = spec["goal"]
    kind = goal["type"]
    row = reset(spec)
    rows = [row]

    def hold(count, **changes):
        nonlocal row
        row = {**row, **changes}
        rows.extend([row] * count)

    if kind in {"access", "cold", "wash", "oven"}:
        for key in goal["order"]:
            hold(32 if kind == "cold" else 12, travel={**row["travel"], key: 0.76})
            hold(8, travel={**row["travel"], key: 0.0}, idle=True)
        if kind == "cold":
            hold(20, cold_C=5.2, ice_C=-16.0)
            hold(20, cold_C=5.0, ice_C=-16.2)
        if kind in {"wash", "oven"}:
            switch = goal["switch"]
            hold(10, idle=False, travel={**row["travel"], switch: 0.9})
            if kind == "wash":
                hold(
                    round(goal["wash_s"] * spec["control_hz"]),
                    wash_s=goal["wash_s"] + 0.1,
                    wash_C=26.0,
                )
            else:
                hold(20, oven_C=sum(goal["air_C"]) / 2, rack_C=goal["rack_C"] + 1.0)
            hold(10, idle=True, travel={**row["travel"], switch: 0.0})
    if "first_ml" in goal:
        first, second = goal["first_ml"] + 10, sum(goal["volume_ml"]) / 2
        hold(10, idle=False, water_ml=first, flow_ml_s=70.0)
        hold(10, idle=True, flow_ml_s=0.0)
        hold(20, idle=False, water_ml=second, flow_ml_s=70.0)
        hold(1, idle=True, flow_ml_s=0.0, drained_ml=second)
    if kind == "temper":
        target = sum(goal["pan_C"]) / 2
        hold(
            25, idle=False, watts=goal["boost_W"] + 75, pan_C=target - 4, pan_J=45000.0
        )
        hold(25, watts=goal["boost_W"] * 0.48, pan_C=target, pan_J=47000.0)
        hold(1, idle=True, watts=0.0)
    if kind in {"plate", "dish"}:
        high = [0.15, 0.0, row["xyz_m"][2] + goal["lift_m"] + 0.03]
        if kind == "dish":
            hold(
                20,
                idle=False,
                pan_C=goal["target_C"],
                pan_J=50000.0,
                watts=goal["full_W"] * 0.9,
            )
        hold(10, supported=False, xyz_m=high)
        if kind == "dish":
            hold(
                round((goal["contact_s"] + 1) * spec["control_hz"]),
                on=goal["pan"],
                supported=True,
                xyz_m=[0.15, 0.0, 1.0],
                dwell_s=goal["contact_s"] + 1,
                core_C=goal["serve_C"] + 3.0,
                surface_C=goal["serve_C"] + 10.0,
                soft=goal["soft"] + 0.01,
                brown=sum(goal["brown"]) / 2,
                steam_g=1.0 if spec.get("liquid_ml") else 0.0,
            )
            hold(12, idle=True, watts=0.0)
            hold(10, on=None, supported=False, xyz_m=high)
        hold(1, supported=True, error_m=0.001, xyz_m=[0.001, 0.0, 0.94])
    hold(spec["hold_ticks"])
    return rows


def changed(rows, i, **changes):
    other = rows[:]
    other[i] = {**rows[i], **changes}
    return other


@pytest.fixture(params=list(STATIONS))
def episode(request):
    name = request.param
    spec = STATIONS[name]
    score = import_module(f"robokitchen.tasks.{name}.evaluator").score
    rows = solved(spec)
    return name, spec, score, rows


def test_station_success_stationary_and_hold(episode):
    _, spec, score, rows = episode
    result = score(spec, rows)
    assert result["success"], result["checks"]
    n = spec["hold_ticks"]
    assert not score(spec, [rows[0]] * (n + 1))["success"]
    assert not score(spec, [rows[0]] + rows[-n:])["success"]
    assert not score(spec, changed(rows, -n, idle=False))["success"]
    assert not score(spec, changed(rows, 1, spill_ml=0.2))["success"]
    late = [rows[0]] * (spec["max_steps"] + 2 - len(rows)) + rows
    assert not score(spec, late)["checks"]["deadline"]
    with pytest.raises(ValueError, match="hold"):
        score(spec, rows[-n:])


def test_station_single_condition_miss(episode):
    name, spec, score, rows = episode
    miss = QUALIFY["near_miss"](name, spec, rows)
    result = score(spec, miss)
    assert not result["success"]
    assert sum(not value for value in result["checks"].values()) == 1
    assert score(spec, rows)["success"]


def test_station_wrong_history_despite_good_endpoint(episode):
    _, spec, score, rows = episode
    goal = spec["goal"]
    kind = goal["type"]

    def reject(trace):
        verdict = score(spec, trace)
        assert not verdict["success"], verdict["checks"]

    if "first_ml" in goal:
        # Keep total delivery, draining and the second pulse. Shorten only the pause.
        stop = next(
            i for i, r in enumerate(rows) if r["water_ml"] and not r["flow_ml_s"]
        )
        reject(rows[:stop] + rows[stop + 3 :])
        reject(changed(rows, -1, drained_ml=0.0))
    if kind in {"access", "cold", "wash", "oven"}:
        first = goal["order"][0]
        opened = next(i for i, r in enumerate(rows) if r["travel"][first] > 0.5)
        closed = next(
            i for i in range(opened + 1, len(rows)) if rows[i]["travel"][first] < 0.1
        )
        reject(rows[: opened + 6] + rows[closed:])
        if len(goal["order"]) > 1:
            swapped = QUALIFY["wrong_order"](goal["order"], rows)
            assert not score(spec, swapped)["checks"]["order"]
            second = goal["order"][1]
            other = next(i for i, r in enumerate(rows) if r["travel"][second] > 0.5)
            reject(changed(rows, other, travel={**rows[other]["travel"], first: 0.75}))
            reject(
                changed(rows, opened, travel={**rows[opened]["travel"], second: 0.75})
            )
        if kind == "cold":
            reject([dict(r, cold_C=4.0) for r in rows])
            reject(changed(rows, 2, stock_m=0.056))
            peak = max(r["ice_C"] for r in rows)
            reject(changed(rows, -1, ice_C=peak))
        if kind in {"oven", "wash"}:
            i = next(i for i, r in enumerate(rows) if r["travel"][goal["switch"]] > 0.5)
            reject(changed(rows, i, travel={**rows[i]["travel"], goal["door"]: 0.35}))
        if kind == "oven":
            reject(changed(rows, 0, oven_C=80.0))
            reject(changed(rows, -1, oven_C=goal["air_C"][1] + 1))
        if kind == "wash":
            reject(changed(rows, -1, wash_s=goal["wash_s"] - 0.1))
    if kind == "temper":
        # Keep every temperature and time sample. Reverse only the power stages.
        power = [r["watts"] for r in rows if r["watts"]]
        reject([dict(r, watts=power.pop()) if r["watts"] else r for r in rows])
        reject(changed(rows, -1, on_hob=False))
        reject(changed(rows, 0, pan_C=55.0))
    if kind in {"plate", "dish"}:
        reject(changed(rows, -1, supported=False))
        reject(changed(rows, -1, flat=False))
        reject(changed(rows, -1, error_m=goal["tol_m"] + 0.001))
        reject(changed(rows, -2, xyz_m=[0.01, 0.0, 0.94]))
        reject([dict(r, xyz_m=[*r["xyz_m"][:2], 0.94]) for r in rows])
        if kind == "plate":
            reject(changed(rows, 2, core_C=40.0))
    if kind == "dish":
        with pytest.raises(ValueError, match="reset"):
            score(spec, changed(rows, 0, pan_C=80.0))
        first = next(i for i, r in enumerate(rows) if r["on"])
        last = max(i for i, r in enumerate(rows) if r["on"])
        reject(changed(rows, first, on_hob=False))
        reject(changed(rows, first + 1, on="other"))
        reject(changed(rows, first, pan_C=goal["entry_C"][0] - 0.5))
        reject(changed(rows, first + 1, pan_C=goal["ceiling_C"] + 1))
        # Seven unpowered samples are insufficient, even with a cold burner at service.
        reject(changed(rows, last - 7, watts=10.0, idle=False))
        reject(changed(rows, last + 1, watts=10.0, idle=False))
        reject(changed(rows, -1, dwell_s=goal["contact_s"] - 0.1))
        reject(changed(rows, -1, core_C=goal["serve_C"] - 0.1))
        reject(changed(rows, -1, char=0.04))
        reject(changed(rows, -1, soft=goal["soft"] - 0.01))
        low, high = goal["brown"]
        reject(changed(rows, -1, brown=low - 0.001 if low else high + 0.001))
        if spec.get("liquid_ml"):
            reject(changed(rows, -1, spilled_g=0.6))
            reject(changed(rows, -1, water_g=4.0))
            if goal["method"] == "simmer":
                reject([dict(r, steam_g=0.0) for r in rows])


@pytest.mark.parametrize(
    ("contacts", "supported"),
    [
        ([], False),
        ([("counter", "serving")], True),
        ([("serving", "counter"), ("robot_finger", "serving")], False),
    ],
)
def test_release_uses_contacts_and_height(contacts, supported):
    """Read the live schema on CPU to guard against scores based on proximity alone."""
    from robokitchen.behaviors.appliances.galley import Galley
    from robokitchen.tasks.station_goals import measure

    model = Galley(
        {"dials": [], "vessels": {}}, {}, {}, ingredient={"grams": 38.0, "water": 0.8}
    )
    live = SimpleNamespace(
        model=model,
        state={},
        start_supply=0.0,
        start_drain=0.0,
        fn={"stations": {"serve": [0.12, 0.04, 0.91]}},
        height=0.02,
        piece=True,
        cooked_on=None,
    )
    env = SimpleNamespace(
        spec={"goal": {"type": "plate"}, "watch": []},
        live=live,
        hits=contacts,
        read=lambda name: (np.array([0.12, 0.04, 0.92]), np.eye(3)),
    )
    row = measure(env)
    assert row["supported"] is supported
    assert row["error_m"] == pytest.approx(0.0)
    assert row["flat"] and row["idle"]
