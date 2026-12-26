"""Edition identity, public boundaries, asset locks and physical controls."""
from importlib import import_module
import json
from pathlib import Path

import pytest

from robokitchen import data
from robokitchen.english import catalog
from robokitchen.english.cook._bindings import BINDINGS, INSTANCES, MODELS
from robokitchen.english.cook.worker import configure
from robokitchen.english.ops.negative import entries
from robokitchen.english.replay import replay


def test_english_inventory():
    summary = catalog.check()
    assert summary["tasks"] == 80
    assert (summary["cooking"], summary["operations"]) == (50, 30)
    assert summary["negative_cases"] == 81
    assert summary["distinct_references"] == 50
    expected = json.loads((catalog.ROOT / "bindings.json").read_bytes())
    assert data.MANIFEST == expected["manifest_sha256"]
    assert all(len({k for k in catalog.keys() if k.startswith(f"{n:02}")}) == 8
               for n in range(1, 11))


def test_edition_slots_do_not_reassign_previous_ids():
    assert catalog.identifier("01C1") == "01/16"
    assert catalog.identifier("10E") == "10/23"
    for bad in (None, 1, "../01C1", "01/08", "03/12", "10/24", "11P", "01C6"):
        with pytest.raises(ValueError):
            catalog.specification(bad)
    for key in catalog.keys():
        slot = catalog.identifier(key)
        assert catalog.key_for(slot) == key
        module = "robokitchen.english.tasks." + slot.replace("/", ".") + ".evaluator"
        assert callable(import_module(module).score)


def test_public_request_cannot_change_private_contract():
    for key in catalog.keys():
        spec = catalog.specification(key)
        spec["negative_cases"].clear()
        assert catalog.specification(key)["negative_cases"]
        for reference in (False, True):
            public = catalog.instruction(key, reference)
            allowed = {"title", "instruction"}
            if reference:
                allowed.add("procedure")
                if key in BINDINGS:
                    allowed.add("ingredients")
                    assert all(set(lot) == {"kind", "quantity", "unit"}
                               for lot in public["ingredients"])
            assert set(public) == allowed
            assert public["title"] and public["instruction"]


def test_all_recipes_and_operation_bindings_have_matching_controls():
    operations = json.loads((catalog.ROOT / "ops/bindings.json").read_text())
    interventions = entries()
    assert set(interventions) == set(operations)
    assert set(BINDINGS) == set(INSTANCES)
    assert set(BINDINGS).isdisjoint(operations)
    assert set(catalog.keys()) == set(BINDINGS) | set(operations)
    all_food = set()
    for key in catalog.keys():
        spec = catalog.specification(key)
        cases = spec["negative_cases"]
        if key in BINDINGS:
            assert spec["scene"] == BINDINGS[key]["native"]["scene"]
            assert set(spec["asset_ids"]) == set(INSTANCES[key].values())
            all_food.update(spec["asset_ids"])
            assert {x["mode"] for x in cases} == ({"raw", "burnt"} if key == "03C4" else {"raw"})
        else:
            assert set(spec["asset_ids"]) == set(operations[key]["assets"])
            assert cases == [{"mode": "negative", "action": interventions[key]["trigger"],
                              "expected": interventions[key]["failure"]}]
    assert set(MODELS) == all_food


def test_reject_wrong_task_or_missing_evidence(tmp_path):
    with pytest.raises(ValueError):
        replay("03C4", tmp_path)
    empty = tmp_path / "03C4"
    empty.mkdir()
    with pytest.raises(ValueError):
        replay("03C4", empty)
    with pytest.raises(ValueError):
        configure(["03C4", "01C1"], negative="raw")
    with pytest.raises(ValueError):
        configure(["01C1"], negative="burnt")


def test_payload_requires_correct_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text('{"files": {}}')
    with pytest.raises(ValueError, match="payload"):
        catalog.check(tmp_path)
