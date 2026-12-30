"""The portable task cards and reset index refer to one edition."""
from collections import Counter

from robokitchen.en26.catalog import catalog, instructions
from robokitchen.en26.metrics import settings


def test_release():
    records = catalog()
    assert len(records) == 80
    budgets = Counter()
    for key, task in records.items():
        assert task["build"] == "en26-638"
        assert task["reset"] == f"scenes/en26/{key}/scene.usda"
        assert task["release_s"] == (5 if key == "06M" else 1)
        brief = instructions(key)
        assert brief["steps" if "C" in key else "procedure"]
        assert task["budget"]["wall_budget_s"] == settings(key, "live")["wall_budget_s"]
        budgets[task["budget"]["wall_budget_s"]] += 1
    assert budgets == {3600: 49, 7200: 31}
    assert "Switch off the hob" in instructions("07C1")["steps"][-1]
    assert "raw" in instructions("01C3")["start"].lower()
