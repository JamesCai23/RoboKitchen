"""No model or simulator. Test the actual dispatcher with a scripted instrument."""
import socket
import time

import pytest

from robokitchen.en26.decisions import verdict
from robokitchen.en26.operation_judge import BINDINGS, assess, bind
from robokitchen.en26.physical import STREAMS
from robokitchen.en26.registry import TASKS, ROOT
from robokitchen.en26.session import Preparation


workspace = pytest.mark.skipif(not (TASKS / "06M" / "criteria.json").is_file(),
                               reason="needs the selected EN26 workspace")


def sample(tick):
    active = 0 < tick < 20
    released = tick >= 20
    readings = {}
    for vessel, start, goal in (("heavy", 24., 80.), ("light", 42., 52.)):
        readings.update({vessel+"_W": 500. if active else 0.,
                         vessel+"_C": goal if released else start,
                         vessel+"_J": 25. * min(tick, 19),
                         vessel+"_ml": 200.,
                         vessel+"_gap_mm": 0. if released else 50.,
                         vessel+"_offset_mm": 0. if released else 300.})
    # Unit sample, not physical evidence. Mirror the same vessel channels.
    # The legacy square burner pulse has no separately scripted passive exchange.
    charges = [dict(bulk=readings[k+"_C"], ml=readings[k+"_ml"],
                    absorbed_J=.505 * readings[k+"_J"], loss_J=0.)
               for k in ("heavy", "light")]
    return dict(tick=tick, readings=readings, charges=charges, release=[20, 20] if released else [None, None],
                support=["/World/Rust80","/World/Jade52"] if released else ["hot", "hot"],
                command=[0, 0] if released else [1, 1], phase="success", reward=1)


def test_coverage():
    assert set(BINDINGS) == set(STREAMS)
    assert assess({"id": "01C3"}, {}, []) == dict(status="unmapped", decision=None)


@workspace
@pytest.mark.parametrize("task", sorted(BINDINGS))
def test_written_bindings(task):
    prep = Preparation(task, "live")
    text = prep.text
    clauses = dict(goal=text["goal"], **BINDINGS[task])
    assert verdict(text, clauses, {name: True for name in clauses}, {})["success"]
    assert bind(prep).report == {}


@workspace
@pytest.mark.parametrize("fault", ["no_reset", "clock_gap", "missing", "nan", "bad_reset"])
def test_invalid_trace(fault):
    prep = Preparation("06M", "paused")
    rows = [sample(t) for t in range(121)]
    if fault == "no_reset":
        del rows[0]
    if fault == "clock_gap":
        del rows[12]
    if fault == "missing":
        del rows[9]["readings"]["light_C"]
    if fault == "nan":
        rows[55]["readings"]["heavy_C"] = float("nan")
        rows[55]["charges"][0]["bulk"] = float("nan")
    if fault == "bad_reset":
        rows[0]["readings"]["heavy_C"] = 80.
        rows[0]["charges"][0]["bulk"] = 80.
    report = assess(prep.evaluation_contract(), prep.text, rows)
    assert report["status"] == "missing_or_invalid" and report["decision"] is None


@workspace
def test_duration_and_labels():
    prep = Preparation("06M", "paused")
    def score(rows):
        return assess(prep.evaluation_contract(), prep.text, rows)["decision"]
    rows = [sample(t) for t in range(121)]
    assert score(rows[:-1])["release_s"] == pytest.approx(4.95)
    assert not score(rows[:-1])["success"]
    assert score(rows)["release_s"] == 5.0
    for row in rows:
        row.update(phase="failure", reward=0, success=False)
    assert score(rows)["success"]
    rows[70]["readings"]["light_C"] = 45.
    rows[70]["charges"][1]["bulk"] = 45.
    assert not score(rows)["success"]
    rows[70] = sample(70)
    rows[7]["readings"]["heavy_ml"] = 0.
    rows[7]["charges"][0]["ml"] = 0.
    assert score(rows)["violations"] == {"heavy_ml": 7}
    assert not score(rows)["success"]


@workspace
def test_residual_heat_and_support():
    prep = Preparation("06M", "paused")
    rows = [sample(t) for t in range(121)]
    for row in rows:
        row["readings"].update(light_W=0., light_J=0., light_C=52.)
        row["charges"][1].update(absorbed_J=0., bulk=52.)
    def score():
        return assess(prep.evaluation_contract(), prep.text, rows)["decision"]
    assert score()["success"]
    rows[-1]["support"].reverse()
    assert not score()["success"]


class Rig:
    joints = [{"home": 0., "unit": "rad", "limits": [-1, 1]}]
    ticks = 0

    def drive(self, row):
        assert row[0] == 0.

    def step(self, steps):
        assert steps == 3
        self.ticks += 1

    def state(self):
        return dict(joint_positions=[0.], end_effectors={}, lift_m=0., base_xy_yaw=[0,0,0])


@workspace
@pytest.mark.parametrize("mode", ["paused", "live"])
@pytest.mark.parametrize("fault", ["none", "bad_support", "missing", "clock"])
def test_operation_session(tmp_path, monkeypatch, mode, fault):
    now = [100.]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda dt: now.__setitem__(0, now[0]+dt))
    prep = Preparation("06M", mode)
    prep.open()
    prep.end()
    judge = bind(prep)

    def measure(rig):
        row = sample(rig.ticks)
        if rig.ticks == 87:
            if fault == "bad_support":
                row["support"].reverse()
            if fault == "missing":
                return {}
            if fault == "clock":
                row["tick"] += 1
        return {"physical": row}

    session = prep.bind(Rig(), None, tmp_path, measure, task="06M",
                        kitchen=prep.row["kitchen"], revision=prep.row["revision"])
    reply = session.call("act", "step", {"actions": [[0.]]*20})
    assert "physical" not in reply and "reward" not in reply
    a,b = socket.socketpair()
    with a,b:
        b.sendall(b'["finish","done",{}]\n')
        result = session.run(a, judge)
    assert result["status"] == "done"
    assert result["simulation_s"] == pytest.approx(6.)
    if fault in {"clock", "missing"}:
        assert result["decision"] is None and judge.report["status"] == "missing_or_invalid"
    else:
        assert result["decision"]["reward"] == int(fault == "none")
        assert judge.report["decision"]["steps"] == 120
    with pytest.raises(ValueError, match="revision mismatch"):
        judge(dict(prep.row, revision="other"), ())
