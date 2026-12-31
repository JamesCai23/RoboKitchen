import json
import os
from pathlib import Path

import pytest

from robokitchen.en26.catalog import catalog
from robokitchen.en26.metrics import settings
from robokitchen.en26.registry import IDS, ROOT, FINAL, public_text, resolve


def test_catalog():
    rows = catalog()
    assert tuple(rows) == IDS
    assert len(rows) == 80
    assert sum(len(row["brief"].get("ingredients", [])) for row in rows.values()) == 571
    assert all("paths" not in row for row in rows.values())
    shrimp = rows["01C3"]["brief"]
    assert "raw" in shrimp["start"].lower()
    assert [i["quantity"] for i in shrimp["ingredients"] if i["name"] == "shrimp"] == [14]
    for task in rows:
        live, paused = (settings(task, mode) for mode in ("live", "paused"))
        assert live.pop("advance_during_deliberation")
        assert not paused.pop("advance_during_deliberation")
        assert live == paused and live["review_s"] == 600


@pytest.mark.skipif(not (ROOT / FINAL / "selected.json").is_file(), reason="workspace unavailable")
def test_briefs_match_current_selection():
    rows = resolve()
    for task, item in catalog().items():
        assert item["revision"] == rows[task]["revision"], f"{task} needs a catalog refresh"
        text = public_text(rows[task])
        assert item["brief"] == {key: text[key] for key in item["brief"]}


@pytest.mark.skipif("EN26_MATERIAL_DIR" not in os.environ, reason="material folder unavailable")
def test_materials():
    pytest.importorskip("pxr.Usd")
    from robokitchen.en26.appearance import open_preview, open_sample
    folder = Path(os.environ["EN26_MATERIAL_DIR"])
    items = json.loads((folder / "index.json").read_text())["tasks"]
    assert len(items) == 15
    assert {k for k,v in items.items() if "sample" in v} == {"01C4", "03C2", "06P", "08C5"}
    for key, item in items.items():
        if "sample" in item:
            stage = open_sample(key, directory=folder)
            assert stage.GetDefaultPrim().GetName() == "Ingredient"
    if (ROOT / FINAL / "selected.json").is_file():
        rows = resolve()
        for key in items:
            scene = ROOT / rows[key]["paths"]["scene"]
            stage = open_preview(scene, key, directory=folder)
            assert stage.GetSessionLayer().dirty and not stage.GetRootLayer().dirty
        with pytest.raises(ValueError, match="mismatched task"):
            open_preview(ROOT / rows["01C4"]["paths"]["scene"], "03C2", directory=folder)
