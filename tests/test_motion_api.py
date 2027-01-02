"""Detached planning, clocked sensor windows and configuration tests without Kit."""

import wave

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robokitchen.harness.control import InvalidCommand, validate
from robokitchen.harness.motion import Planner
from robokitchen.renderers.audio.microphone import Microphone


def fixture():
    joints = []
    for i in range(20):
        a = np.eye(4)
        a[:3, 3] = [0.07, 0, 0]
        if i % 8 < 6:
            a[:3, :3] = Rotation.from_euler("x", 0.5 if i % 2 else -0.5).as_matrix()
        joints.append(
            {
                "name": f"joint{i}",
                "unit": "rad",
                "limits": [-3, 3],
                "increment": 0.04,
                "parent": a.tolist(),
                "child": np.eye(4).tolist(),
            }
        )
    q = [0.0] * 20
    q[16] = 1.0
    return Planner(joints, {"joint_positions": q}, q, 20)


def test_numpy_planner_two_arms_no_scene_access():
    p = fixture()
    goals = []
    changed = p.q.copy()
    changed[[0, 8]] = [0.12, -0.08]
    for arm in ("left", "right"):
        pos, r, _ = p.fk(changed, arm)
        goals.append(
            {
                "target": arm,
                "position": pos.tolist(),
                "quaternion_wxyz": np.roll(
                    Rotation.from_matrix(r).as_quat(), 1
                ).tolist(),
            }
        )
    result = p.query(
        "solve_ik", {"candidates": [goals, [dict(goals[0], position=[4.0, 5.0, 2.0])]]}
    )
    assert [x["reachable"] for x in result["results"]] == [True, False]
    assert p.q[0] == p.q[8] == 0
    plan = p.query("plan_motion", {"goals": goals, "endpoint_hold_steps": 2})
    assert plan["planner_status"] == "Success"
    assert plan["actions"][-1] == plan["actions"][-3]
    validate("step", {"actions": plan["actions"]}, p.joints, p.last, p.q, 40)
    for arm, target in zip(("left", "right"), goals):
        assert (
            np.linalg.norm(p.fk(plan["actions"][-1], arm)[0] - target["position"])
            < 0.004
        )


def test_goals_and_budgets():
    p = fixture()
    base = {"target": "base", "position_xy": [0.05, -0.1], "yaw": 0.1}
    lift = {"target": "lift", "position_z": 0.9}
    p.q[0] = 0.03  # Compliance must not change untargeted joint commands.
    goal = p.query("plan_motion", {"goals": [base, lift]})
    assert all(row[0] == 0 for row in goal["actions"])
    assert goal["actions"][-1][-4:] == pytest.approx([0.9, 0.05, -0.1, 0.1])
    for bad in [
        [base, base],
        [dict(lift, position_z=float("inf"))],
        [dict(base, extra=1)],
        [{"target": "knob", "position_z": 0.2}],
    ]:
        with pytest.raises(InvalidCommand):
            p.query("plan_motion", {"goals": bad})
    assert (
        p.query("plan_motion", {"goals": [dict(lift, position_z=9)]})["actions"] == []
    )


def test_audio_intervals_and_position(tmp_path):
    mic = Microphone()

    def tick(hit):
        mic.advance(0.05, np.array([0.0, 0.0, 1.0]), 0.0, hit, {})

    tick({("robot_fl_link8", "fridge"): (0.18, (0.0, 1.0, 1.0))})
    a = mic.capture(tmp_path, "first", 0.05)
    with wave.open(str(tmp_path / a["path"])) as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (
            2,
            48000,
            2400,
        )
        audio = np.frombuffer(wav.readframes(2400), dtype="<i2").reshape(-1, 2)
        assert np.linalg.norm(audio[:, 0]) > np.linalg.norm(audio[:, 1]) > 0
    assert not mic.capture(tmp_path, "same", 0.05)["available"]
    for _ in range(82):
        tick({})
    b = mic.capture(tmp_path, "last", 4.15)
    assert b["gap_s"] == pytest.approx(0.1)
    assert b["end_s"] - b["start_s"] == pytest.approx(4.0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_encoder_roundoff_at_end_stops(sign):
    joints = [{"unit": "m", "limits": [-0.02, 0.02]}]
    limit = sign * 0.02
    measured = [limit + sign * 1.5e-8]
    request = {"actions": [measured]}
    assert validate("step", request, joints, [limit], measured, 1) == [[limit]]
    assert abs(measured[0]) > abs(limit)
    for q in (limit + sign * 2e-6, float("nan"), float("inf"), 0.0):
        with pytest.raises(InvalidCommand):
            validate("step", {"actions": [[q]]}, joints, [limit], measured, 1)
