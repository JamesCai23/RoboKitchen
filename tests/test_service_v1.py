"""Counterexample tests for the local CPU service tasks. No Kit or robot imports."""

import csv
import json
import tempfile
from pathlib import Path

import pytest
from robokitchen.tasks import service

KEYS = tuple(f"{n:02d}{suffix}" for n in range(1, 11) for suffix in "PME")


def test_design():
    cat = service.catalog()
    assert tuple(cat) == KEYS
    assert sum(t["simple"] for t in cat.values()) == 15
    for task in cat.values():
        assert (service.runtime_data.root() / task["scene"]).exists()
        assert task["instruction"] and task["recipe"] and len(task["steps"]) >= 3
        assert all(isinstance(x, str) and x for x in task["steps"])


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("variant", service.VARIANTS)
def test_trace_and_independent_score(key, variant):
    record = service.run(key, variant)
    result = json.loads(json.dumps(record, allow_nan=False))
    assert result == record
    checks = record["checks"]
    assert checks and all(isinstance(v, bool) for v in checks.values())
    assert checks["continuous"]
    assert record["success"] is (variant == "reference"), (key, variant, checks)
    assert record["success"] is all(checks.values())
    # No identity, success, action text, or variant is provided to score().
    samples = record["rows"]
    assert all("success" not in row and "variant" not in row for row in samples)
    assert len(samples) > service.HOLD
    assert service.score(key, samples) == {
        "success": record["success"],
        "checks": checks,
    }


def test_rinse_order_same_endpoints_and_soil():
    good = service.run("08P")["rows"][-1]
    bad = service.run("08P", "near_miss")
    end = bad["rows"][-1]
    assert good["xyz_m"] == end["xyz_m"]
    for item in ("produce", "second"):
        assert good[item + "_soil_mg"] == pytest.approx(end[item + "_soil_mg"])
        assert (
            bad["checks"][item + "_washed"] and not bad["checks"][item + "_two_sinks"]
        )


def test_spill_hidden_by_refill():
    bad = service.run("08M", "near_miss")
    end = bad["rows"][-1]
    assert end["left_ml"] == pytest.approx(100.0)
    assert end["supply_ml"] - end["left_ml"] == pytest.approx(end["spill_ml"])
    assert end["spill_ml"] > 10 and bad["checks"]["balance"]
    assert [k for k, v in bad["checks"].items() if not v] == ["dry"]


@pytest.mark.parametrize(
    "key,fields",
    [
        ("02P", ("left_ml", "right_ml")),
        ("06P", ("a_g", "b_g")),
        ("09P", ("a_g", "b_g")),
    ],
)
def test_same_sum_wrong_distribution(key, fields):
    a, b = fields
    good = service.run(key)["rows"][-1]
    bad = service.run(key, "near_miss")["rows"][-1]
    assert good[a] + good[b] == pytest.approx(bad[a] + bad[b])
    assert abs(good[a] - bad[a]) > 20 and good[a] == pytest.approx(bad[b])


def test_empty_washer_counts_as_a_machine_cycle_only():
    result = service.run("03M", "near_miss")
    assert result["checks"]["washing"] and not result["checks"]["seat_RiceBowl"]


def test_controls_do_not_imply_coupling():
    rows = service.run("07M", "near_miss")["rows"]
    assert max(r["a_level"] for r in rows) > 0.7
    assert max(r["a_W"] for r in rows) == 0
    assert rows[-1]["a_J"] == 0


def test_oven_tracks_lag_and_overheat():
    early = service.run("09M", "near_miss")["rows"][-1]
    assert 74 < early["air_C"] < 84 and early["rack_C"] < 51
    assert not service.run("10M", "near_miss")["checks"]["overshoot"]


def test_cut_and_return_cannot_be_inferred_from_last_row():
    rows = service.run("05P")["rows"]
    assert rows[-1]["piece_a_g"] + rows[-1]["piece_b_g"] == pytest.approx(60.0)
    for row in rows:
        row["brace_N"] = 0.0
    assert not service.score("05P", rows)["checks"]["sequence"]
    rows = service.run("04P", "near_miss")["rows"]
    assert rows[-1]["pack_g"] == 90.0 and rows[-1]["seal"] == 1.0
    assert not service.score("04P", rows)["checks"]["restored"]


def test_invalid_inputs_and_discontinuities():
    rows = service.run("01E")["rows"]
    rows[-3]["xyz_m"]["zucchini"][0] += 0.01
    assert not service.score("01E", rows)["checks"]["landed"]
    del rows[3]
    assert not service.score("01E", rows)["checks"]["continuous"]
    rows[2]["time_s"] = float("nan")
    with pytest.raises(ValueError):
        service.score("01E", rows)
    with pytest.raises(ValueError):
        service.run("01E", "unknown")
    with pytest.raises(KeyError):
        service.run("00P")
    with pytest.raises(ValueError):
        service.score("01E", [])


def test_export_and_reference_windows():
    folder = Path(__file__).parent / "fixtures"
    with (folder / "windows.csv").open() as stream:
        entries = list(csv.DictReader(stream))
    assert [x["key"] for x in entries] == list(KEYS)
    for item in entries:
        assert item["gap"] and item["timing"]
        if item["video"]:
            path = Path(item["video"])
            assert (path.name == "trace.mp4") == (item["kind"] == "QA")
        else:
            assert not item["kind"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        index = service.export(root, ["01P", "10E"])
        assert len(index) == 6
        assert index == json.loads((root / "index.json").read_text())
        for item in index:
            data = json.loads((root / item["file"]).read_text())
            assert item["samples"] == len(data["rows"])
            assert (
                service.score(item["key"], data["rows"])["success"] == item["success"]
            )
