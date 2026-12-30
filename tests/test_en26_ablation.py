from itertools import product

from robokitchen.en26.catalog import catalog
from robokitchen.en26.metrics import PROTOCOL
from robokitchen.en26.observation import PROFILES


def test_preregistered_conditions():
    panel = PROTOCOL["development_ablation"]
    assert panel["status"] == "preregistered_plan_only"
    assert panel["exclude_pilots"] and panel["freeze_before_holdout"]
    tasks = panel["task_ids"]
    assert tasks == ["01C3", "02C3", "03C4", "04C3", "05C4", "06M", "07C1", "08C5", "09M", "10M"]
    current = catalog()
    assert panel["selection"] == {k: current[k]["revision"] for k in tasks}
    cells = [(r["mode"], r["video"], r["profile"]) for r in panel["conditions"]]
    clock, sensors = (set(cells[i] for i in panel["views"][name]) for name in ("video_clock", "sensors"))
    assert clock == set(product(("live", "paused"), (True, False), ("full",)))
    assert sensors == set(product(("live",), (True,), PROFILES))
    assert clock & sensors == {cells[panel["shared_condition"]]} == {("live", True, "full")}
    assert clock | sensors == set(cells) and len(cells) == len(set(cells)) == 7
    assert panel["runs_per_model_seed"] == len(cells) * len(tasks) == 70
    history = PROTOCOL["historical_proposals"]
    assert history["status"] == "superseded_not_scheduled"
    assert {k: len(v) for k, v in history["subsets"].items()} == {"video_clock": 12, "sensors": 6}
