"""CPU-only tests for the real robot dispatcher. No physics or policy claims."""
import socket
import time
from unittest.mock import patch

import pytest

from robokitchen.en26.metrics import outcome
from robokitchen.en26.registry import TASKS, ROOT, IDS, config
from robokitchen.en26.session import Preparation
from robokitchen.en26.physical import scan

pytestmark = pytest.mark.skipif(not (TASKS / "06M" / "criteria.json").is_file(), reason="requires installed task contracts")


class Rig:
    joints = [{"home": 0., "limits": [-1.,1.], "unit": "rad"}]
    position = 0.
    substeps = 0

    def drive(self, row):
        self.position = row[0]

    def step(self, n):
        self.substeps += n

    def state(self):
        return {"joint_positions": [self.position]}


def bind(p):
    return p.bind(Rig(), None, None, lambda env: {"private_N": 7.}, task=p.task,
                  kitchen=p.row["kitchen"], revision=p.row["revision"])


@pytest.mark.parametrize("task", IDS)
@pytest.mark.parametrize("mode", ["live", "paused"])
def test_panel(task, mode, monkeypatch):
    now = [100.]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda s: now.__setitem__(0,now[0]+s))
    p = Preparation(task, mode)
    public = p.open()
    assert public["review_s"] == 600 and "paths" not in public
    now[0] += 600
    p.end()
    s = bind(p)
    now[0] += 1.01
    reply = s.call("1","step",{"actions":[[.05],[.10]]})
    ticks = 22 if mode == "live" else 2
    assert s.env.substeps == 3*ticks
    assert reply["time_s"] == ticks/20
    assert not any(k.startswith("remaining_") for k in reply)
    assert "simulation_s" not in public and "inference_s" not in public
    assert public["wall_budget_s"] == 14400 and public["simulation_budget_s"] == 10800
    assert "private_N" not in reply and s.rows[-1]["private_N"] == 7.
    assert s.inference_s == pytest.approx(1.01)
    witnesses = dict.fromkeys(config(task)["progress_milestones"], True)
    assert outcome(task,success=True,witnesses=witnesses)["progress"] == 1
    assert outcome(task,success=True,witnesses=witnesses,timeout=True)["reward"] == 0
    for key in witnesses:
        variant = dict(witnesses, **{key:False})
        assert outcome(task,success=False,witnesses=variant)["progress"] == pytest.approx(1-1/len(witnesses))
    witnesses.popitem()
    with pytest.raises(ValueError):
        outcome(task,success=True,witnesses=witnesses)
    now[0] += public["wall_budget_s"]
    with pytest.raises(TimeoutError, match="wall"):
        s.tick(settle=True)
    assert s.env.substeps == 3*ticks


def test_review_and_cutoff():
    p = Preparation("01C3","paused")
    with patch("time.monotonic",side_effect=[0,601]):
        p.open()
        with pytest.raises(ValueError,match="expired"):
            p.end()
    with pytest.raises(ValueError):
        bind(p)
    p = Preparation("07C1","paused")
    p.open()
    p.end()
    s = bind(p)
    s.start -= p.budget["wall_budget_s"]+1
    with pytest.raises(TimeoutError,match="wall"):
        s.call("1","step",{"actions":[[0.]]})
    assert not s.steps


def test_real_socket():
    p = Preparation("06M","paused")
    p.open()
    p.end()
    s = bind(p)
    a,b = socket.socketpair()
    with a,b:
        b.sendall(b'["uuid","done",{}]\n')
        r = s.run(a,lambda row,frames: None)
        assert r["status"] == "done" and r["decision"] is None
        assert r["simulation_s"] == p.row["release_s"]
        assert b.recv(1024).startswith(b"go\n")


def test_gaps_ignored_labels_and_missing_values():
    rules = dict(ordered=[dict(stage=t, limits={"kg":[1,None]},hold_s=.1)
                          for t in ("measure","fill","assemble")],
                 always={},final={"ml":[5,5]},dwell_s=1.)
    rows = [dict(tick=t,values={"kg":0,"ml":0},command={},completed=True) for t in range(20)]
    assert scan("02P",rows,rules)["progress"] == 0
    with pytest.raises(ValueError,match="tick gap"):
        scan("02P",rows[:5]+rows[6:],rules)
    rows[0]["values"]["kg"] = float("nan")
    with pytest.raises(ValueError):
        scan("02P",rows,rules)
