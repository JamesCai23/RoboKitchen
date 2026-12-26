"""Private v1 tests. Do not change the published catalog when v1 is disabled."""

from copy import deepcopy

import pytest

from robokitchen import data, tasks
from robokitchen.harness import suite
from robokitchen.tasks import batch



@pytest.fixture()
def meals(monkeypatch):
    monkeypatch.setenv("ROBOKITCHEN_MEALS", "1")
    return {
        key: s
        for key, s in tasks.catalog().items()
        if s.get("goal", {}).get("type") == "batch"
    }


def test_count_binding_and_options(meals, monkeypatch):
    assert len(meals) == 50
    assert suite.check_bindings(data.root(), meals) == 50
    assert {id[:2] for id in meals} == {f"{i:02}" for i in range(1, 11)}
    assert all(len(batch.items(s)) >= 8 for s in meals.values())
    assert len({s["goal"]["method"] for s in meals.values()}) == 40
    assert tasks.identifier("island_skillet_shrimp") == "06/11"
    monkeypatch.delenv("ROBOKITCHEN_MEALS")
    assert len(tasks.catalog()) == 50
    with pytest.raises(ValueError):
        tasks.identifier("06/11")


@pytest.mark.parametrize(
    "key", ["01/11", "01/12", "02/12", "06/11", "06/12", "08/12", "10/11", "10/14"]
)
def test_wrong_procedure_same_destination(meals, key):
    from robokitchen.tasks.meal_reference import simulate

    spec = meals[key]
    ref, rows = simulate(spec)
    bad, other = simulate(spec, "counterfactual")
    assert ref["success"] and not bad["success"]
    assert {p: x["xyz"] for p, x in rows[-1]["parts"].items()} == {
        p: x["xyz"] for p, x in other[-1]["parts"].items()
    }
    assert (
        bad["checks"]["plate"]
        and bad["checks"]["heated"]
        and bad["checks"]["temperature"]
    )
    if key in ("02/12", "08/12"):
        assert bad["diagnostics"]["steam_g"] > 0.3
        assert not bad["checks"]["post_entry_simmer"]


@pytest.mark.parametrize(
    "pair",
    [
        ("01/11", "01/12"),
        ("02/11", "02/12"),
        ("03/11", "03/12"),
        ("06/11", "06/12"),
        ("08/11", "08/12"),
    ],
)
def test_matched_replay(meals, pair):
    from robokitchen.tasks.meal_reference import HZ, simulate

    a, b = [meals[key] for key in pair]
    for field in ("liquid_ml", "food", "portions", "parking_m", "scene", "heading_rad"):
        assert a.get(field) == b.get(field)
    for spec, foil in ((a, b), (b, a)):
        pos, rows = simulate(spec)
        assert pos["success"]
        opposite = batch.score(foil, rows, sample_hz=HZ)
        assert not opposite["success"] and opposite["checks"]["plate"], pair


def test_one_absent_piece_and_late(meals):
    from robokitchen.tasks.meal_reference import HZ, simulate

    s = meals["08/12"]
    pos, rows = simulate(s)
    absent = deepcopy(rows[10]["parts"])
    absent.pop(next(iter(absent)))
    rows[10]["parts"] = absent
    assert not batch.score(s, rows, sample_hz=HZ)["checks"]["identity"]
    late, _ = simulate(s, "delayed")
    assert late["checks"]["plate"] and not late["checks"]["delivery_window"]
    assert pos["success"] and not late["success"]


def test_boundaries_and_static_inputs(meals):
    spec = meals["06/11"]
    spec["portions"][0]["xy_m"] = spec["portions"][1]["xy_m"]
    with pytest.raises(ValueError, match="overlap"):
        suite.validate("06/11", spec)
    s = meals["01/11"]
    s["goal"]["max_contact_s"] = 0
    with pytest.raises(ValueError, match="limits"):
        suite.validate("01/11", s)


@pytest.mark.parametrize("key", ["08/12", "02/12"])
def test_simmer_requires_continuous_full_load(meals, key):
    from robokitchen.tasks.meal_reference import HZ, simulate

    spec = meals[key]
    pan = spec["goal"]["pan"]
    _, rows = simulate(spec)
    start = next(
        i
        for i, r in enumerate(rows)
        if all(p["site"] == pan for p in r["parts"].values())
    )

    # Isolate the temporal predicate on an otherwise unchanged trace.
    def rate_probe(intervals):
        amount = 0
        for i, row in enumerate(rows):
            if any(lo < i <= hi for lo, hi in intervals):
                amount += 0.08 / HZ
            row["pans"][pan]["steam"] = amount
        return batch.score(spec, rows, sample_hz=HZ)["checks"]["post_entry_simmer"]

    assert rate_probe([(start, start + 5 * HZ)])
    assert not rate_probe([(start, start + 5 * HZ - 1)])
    assert not rate_probe([(start, start + 3 * HZ), (start + 4 * HZ, start + 7 * HZ)])
    # Last piece arrives after the five-second burst. The other 11 do not suffice.
    for row in rows[start : start + 5 * HZ]:
        row["parts"]["tofu_12"]["site"] = "prep"
    assert not rate_probe([(start, start + 5 * HZ)])
