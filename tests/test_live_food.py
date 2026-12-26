"""CPU checks for the task-specific blade contact and completion predicate."""

import numpy as np
import pytest

from robokitchen.behaviors.interaction.cutting.contact import press
from robokitchen.behaviors.interaction.cutting.specimen import sample
from robokitchen.tasks import load_evaluator

score = load_evaluator("split_zucchini").score


def test_cut_requires_support_load_and_an_edge():
    b = sample("zucchini")
    point = np.array([0.002, 0, 0.005])
    pos = np.array([0.002, -0.1735, 0.04])

    def contact(f=None, force=12.0, support=11.0, origin=pos):
        return press(b, f, (origin, np.eye(3)), point, force, support, 0.05)

    assert contact(support=0) == (None, None)
    assert contact(origin=pos + [0, 0.17, 0]) == (None, None)
    f, pieces = contact(force=0.5)
    assert pieces is None and f.travel == 0
    for _ in range(10):
        f, pieces = contact(f)
        if pieces:
            break
    assert b.retired and len(pieces) == 2
    assert f.work_J > 0
    assert sum(p.inventory() for p in pieces) == pytest.approx(b.inventory(), abs=1e-8)
    assert min(p.mass for p in pieces) > 0
    assert pieces[0].mass != pytest.approx(pieces[1].mass)


def test_board_goal_is_held_after_cut():
    init = {"food": {"splits": []}, "on_board": [], "knife_clear": True}
    row = {
        "food": {"splits": [{"source": "prep_slice"}]},
        "on_board": [[-0.01, 0, 0.04], [0.01, 0, 0.04]],
        "knife_clear": True,
    }

    def result(last):
        return score({"hold_ticks": 2}, [init, row, last])["success"]

    assert result(row)
    assert not result(dict(row, knife_clear=False))
    assert not result(dict(row, on_board=[]))
    assert not result(dict(row, on_board=[[-0.02, 0, 0.04], [0.01, 0, 0.04]]))


def test_incomplete_guide_never_reuses_a_previous_success(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).parents[1] / "tools/qualify_tasks.py"
    spec = importlib.util.spec_from_file_location("qualify_tasks", script)
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    name = "split_zucchini"
    monkeypatch.setattr(review, "catalog", lambda: {name: {}})
    monkeypatch.setattr(review, "check", lambda specs: {"definitions": {name: "a"}})
    monkeypatch.setattr(
        review, "qualify", lambda *args: {"ready": True, "dataset": "trial"}
    )
    previous = tmp_path / "passed"
    previous.mkdir()
    (previous / "resets.json").write_text(
        '{"split_zucchini":{"ok":true,"fixture":{"success":true}}}'
    )
    (tmp_path / "resets.json").write_text('{"split_zucchini":{"ok":true}}')
    assert review.report([previous, tmp_path])["ready"]
    guide = tmp_path / name / "guide"
    guide.mkdir(parents=True)
    (guide / "integrated.json").write_text('{"checks":{"loaded":false}}')
    failed = review.report([previous, tmp_path])
    assert not failed["ready"]
    assert failed["unqualified"] == [name]
    assert not failed["attempts"][-1]["success"]
