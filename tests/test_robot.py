"""Robot-only boundary checks, including a no-model RoboWild integration test."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from robokitchen.harness import TOOLS
from robokitchen.harness.control import Episode, InvalidCommand
from robokitchen.harness.evaluate import evaluate
from robokitchen.harness.runtime import bridge, interact
from robokitchen.harness.sensors import microphone, surface_map, thermal_preview
from robokitchen.harness.workspace import catalog, prepare, reference
from robokitchen.tasks import load_evaluator

score = load_evaluator("close_fridge").score

SPEC = catalog()["close_fridge"]


class Robot:
    joints = [{"limits": [-2, 2], "home": 0, "unit": "rad"}] * 6 + [
        {"limits": [0, 0.04], "home": 0, "unit": "m"}
    ] * 2

    def __init__(self):
        self.poses = []

    def drive(self, row):
        self.poses.append(row)

    def step(self, n):
        assert n == 3

    def state(self):
        return {"joint_positions": [0] * 8}


def episode(mode="offline"):
    return Episode(
        Robot(),
        None,
        None,
        SPEC,
        {"timing": mode, "latency_ms": 51 if mode == "latency" else 0, "timeout": 60},
        lambda env: {},
    )


def test_robot_boundary_and_atomic_batches():
    assert TOOLS == (
        "get_scene_state",
        "get_robot_state",
        "solve_ik",
        "plan_motion",
        "step",
        "done",
    )
    e = episode()
    for i, (name, args) in enumerate(
        [
            ("set_joint", {}),
            ("get_scene_state", {"camera": "overhead"}),
            ("get_robot_state", {"path": "/World"}),
            ("step", {"actions": [[0] * 8], "extra": 1}),
            ("step", {"actions": [[0] * 8, [1] * 8]}),
            ("step", {"actions": [[float("nan")] * 8]}),
            ("step", {"actions": [[False] * 8]}),
            ("step", {"actions": [[0] * 7]}),
            ("step", {"actions": [[0] * 8] * 41}),
            ("step", {"actions": [[0] * 7 + [0.01]]}),
        ]
    ):
        with pytest.raises(InvalidCommand):
            e.call(str(i), name, args)
    assert not e.env.poses
    valid = {"actions": [[0.025] + [0] * 7]}
    e.call("batch", "step", valid)
    with pytest.raises(InvalidCommand):
        e.call("batch", "step", valid)
    e.call("end", "done", {})
    with pytest.raises(InvalidCommand):
        e.call("late", "step", valid)
    assert e.steps == 1


def test_world_clock_during_thinking(monkeypatch):
    live = episode("realtime")
    monkeypatch.setattr(live, "clock", lambda: 0.211)
    live.catch_up()
    assert live.t == 0.2 and not live.env.poses
    for mode, count in (("offline", 1), ("latency", 3)):
        e = episode(mode)
        e.catch_up()
        e.call("step", "step", {"actions": [[0] * 8]})
        assert len(e.rows) == 1 + count and len(e.env.poses) == 1


def test_only_final_goal_counts(tmp_path):
    rows = [
        {
            "tick": i,
            "wall_s": i / 20,
            "angle_deg": 17 if i == 0 else 1,
            "freezer_deg": 22 if i == 0 else 1,
            "hand_clearance_m": 0.1,
            "door_contacts": ["robot_fl_camera_stand"] if i == 1 else [],
            "action": None,
        }
        for i in range(22)
    ]
    assert score(SPEC, rows)["success"]
    rows[-10]["angle_deg"] = 4
    assert not score(SPEC, rows)["success"]
    rows[-10]["angle_deg"] = 1
    rows[-1]["hand_clearance_m"] = 0.01
    assert not score(SPEC, rows)["success"]
    rows[-1]["hand_clearance_m"] = 0.2
    data = {
        "rows": rows,
        "steps": 0,
        "task": "close_fridge",
        "backend": "script",
        "status": "done",
        "timing": "realtime",
        "scene": SPEC["scene"],
        "calls": [],
    }
    target = tmp_path / "robot.json"
    target.write_text(json.dumps(data))
    assert evaluate(tmp_path)["clock_valid"]
    data["rows"][-1]["wall_s"] += 0.8
    target.write_text(json.dumps(data))
    result = evaluate(tmp_path)
    assert not result["clock_valid"] and result["success"]
    data["rows"].pop(2)
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        evaluate(tmp_path)


def test_surface_occlusion_and_audio_contract():
    pan = SimpleNamespace(
        xyz=np.array([[0, 0, 0.0]]), T=np.array([80.0]), h=0.1, spec={"radius_m": 0.15}
    )
    surfaces = [("/p", np.array([0, 0, 1]), np.eye(3), pan)]
    z = np.array([[1.0, 1.0, np.inf, 1.0, 0.5]])
    labels = {"1": "/p/metal", "2": "/near", "3": "/p_hidden"}
    raw = surface_map(
        z,
        np.array([[1, 2, 1, 3, 1]]),
        labels,
        (np.zeros(3), np.eye(3), 100),
        surfaces,
        stride=1,
    )
    assert raw.tolist() == [[35315, 0, 0, 0, 0]]
    assert not thermal_preview(raw)[0, 1:].any()
    assert microphone(0.3)["start_s"] == 0 and not microphone(3)["available"]


def test_public_workspace_and_reference(tmp_path):
    recipe = tmp_path / "recipe.txt"
    recipe.write_text("Wash the vegetables.")
    work = tmp_path / "public"
    work.mkdir()
    hashes = prepare(
        work,
        SPEC,
        Robot.joints,
        {
            "reference": recipe,
            "instruction": "recipe",
            "timeout": 60,
            "timing": "offline",
        },
    )
    assert list(hashes) == ["reference/recipe.txt"]
    assert "closed_deg" not in (work / "TASK.md").read_text()
    assert "appliance" not in (work / "API.md").read_text()
    with pytest.raises(ValueError):
        reference(work, "goal", recipe)


def test_video_reference(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "sample.avi"
    clip = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(12):
        clip.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
    clip.release()
    _, frames = reference(tmp_path, "video", path)
    assert len(frames) == 8 and "1.100s" in list(frames)[-1]


@pytest.mark.skipif(
    not os.getenv("ROBOWILD_PYTHON"),
    reason="requires a separate RoboWild-Harness environment",
)
def test_public_script_via_upstream_gateway(tmp_path):
    script = tmp_path / "actor.py"
    script.write_text("""from robot import robot, RobotError
assert 'angle_deg' not in robot.get_robot_state()
try:
    robot.step(actions=[[0]*8,[1]*8])
except RobotError:
    pass
else:
    raise AssertionError("Invalid action accepted")
robot.step(actions=[[0]*8])
robot.done()
""")
    opts = {
        "backend": "script",
        "script": script,
        "model": None,
        "runner_python": os.environ["ROBOWILD_PYTHON"],
        "timeout": 10,
        "instruction": "goal",
        "reference": None,
        "timing": "offline",
    }
    work = tmp_path / "public"
    work.mkdir()
    prepare(work, SPEC, Robot.joints, opts)
    with bridge(tmp_path, opts) as channel:
        e = episode()
        assert interact(channel, e) == "done"
        assert len(e.env.poses) == 1
