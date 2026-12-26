"""CPU contracts for multi-piece station tasks. No Kit or physical success claims."""

import json
import sys
from types import SimpleNamespace

import pytest

from robokitchen import data
from robokitchen.harness import appliances, probe, reset, suite, workspace
from robokitchen.harness.control import Episode


@pytest.fixture
def batch():
    return {
        "category": "cook",
        "scene": "scenes/kitchen_06/scene.usda",
        "instruction": "Cook and serve the shrimp and tofu.",
        "recipe": "Preheat the pan and add both ingredients.",
        "parking_m": [0.286, -0.577, 0],
        "heading_rad": -1.5707963267948966,
        "control_hz": 20,
        "hold_ticks": 20,
        "max_steps": 18000,
        "max_calls": 3600,
        "timeout_s": 900,
        "watch": ["Jet0"],
        "portions": [
            {"id": "tail_01", "kind": "shrimp", "support": "prep", "xy_m": [-0.04, 0]},
            {"id": "cube_02", "kind": "tofu", "support": "prep", "xy_m": [0.04, 0]},
        ],
        "goal": {
            "type": "batch",
            "pan": "Saute",
            "dial": "Jet0",
            "service": "rear_pass",
        },
    }


@pytest.fixture
def dispatch(monkeypatch):
    """Isolate dispatch from the meal judge and its optional task registry."""
    received = []
    judge = SimpleNamespace(validate=lambda spec, require: received.append(spec))
    monkeypatch.setitem(sys.modules, "robokitchen.tasks.batch", judge)
    return received


def test_batch_dispatch_and_digest(batch, dispatch):
    board = workspace.catalog()["two_pan_finish"]
    board["goal"] = {"type": "batch"}
    for spec in (board, batch):
        assert suite.validate("private_meal", spec) == suite.digest(spec)
    assert dispatch == [board, batch]
    for room in ("00", "6", "11", "../10"):
        invalid = dict(batch, scene=f"scenes/kitchen_{room}/scene.usda")
        with pytest.raises(ValueError, match="room"):
            suite.validate("bad", invalid)
    with pytest.raises(ValueError, match="unknown episode"):
        suite.validate("bad", dict(board, portions=batch["portions"]))
    assert dispatch == [board, batch]


def test_station_reset_rejected_before_judge(batch, dispatch):
    with pytest.raises(ValueError, match="mixed portion"):
        suite.validate("bad", dict(batch, portion="shrimp"))
    for items in ([], None, [batch["portions"][0]] * 2):
        with pytest.raises(ValueError):
            suite.validate("bad", dict(batch, portions=items))
    assert not dispatch


def test_installed_bindings(batch, dispatch, monkeypatch):
    root = data.root()
    if not (root / batch["scene"]).is_file():
        pytest.skip("Expanded kitchen dataset is not installed")
    # A private draft has no registered evaluator yet.
    monkeypatch.setattr(suite, "identifier", lambda name: "06/11")
    judge = SimpleNamespace(measure=lambda env: {}, score=lambda spec, rows: {})
    monkeypatch.setattr(suite, "load_evaluator", lambda name: judge)
    specs = {"private_meal": batch}
    assert suite.check_bindings(root, specs) == 1
    batch["portions"][1]["support"] = "Saute"
    assert suite.check_bindings(root, specs) == 1
    batch["portions"][1]["xy_m"] = [0.2, 0]
    with pytest.raises(ValueError, match="outside vessel"):
        suite.check_bindings(root, specs)
    batch["portions"][1]["support"] = "missing"
    with pytest.raises(ValueError, match="portion support"):
        suite.check_bindings(root, specs)
    batch["portions"][1]["support"] = "prep"
    batch["watch"].append("Jet1")
    batch["goal"]["pans"] = [
        {"name": "Saute", "dial": "Jet0"},
        {"name": "Casserole", "dial": "Jet1"},
    ]
    assert suite.check_bindings(root, specs) == 1
    batch["goal"]["pans"][1]["dial"] = "Jet0"
    with pytest.raises(ValueError, match="wrong burner"):
        suite.check_bindings(root, specs)


def test_opt_in_meal_registry(monkeypatch):
    monkeypatch.setenv("ROBOKITCHEN_MEALS", "1")
    meals = {
        name: s
        for name, s in workspace.catalog().items()
        if s.get("goal", {}).get("type") == "batch"
    }
    if not meals or not (data.root() / "scenes/kitchen_10").is_dir():
        pytest.skip("Local ten-room meal catalog and dataset required")
    assert {s["scene"] for s in meals.values()} == suite.SCENES
    assert suite.check_bindings(data.root(), meals) == len(meals)


def test_board_reset_keeps_current_private_definition(monkeypatch):
    env = SimpleNamespace(
        live=SimpleNamespace(valves={}, goal=False),
        settle_tote=lambda: None,
        step=lambda n: None,
        reset=lambda: None,
    )
    monkeypatch.setitem(
        sys.modules,
        "robokitchen.backends.isaacsim.arm",
        SimpleNamespace(ArmKitchen=lambda *args, **kwargs: env),
    )
    spec = workspace.catalog()["two_pan_finish"]
    assert reset.setup(None, spec).spec is spec
    other = workspace.catalog()["mixed_skillet"]
    assert reset.setup(None, other, env).spec is other


def test_appliance_discovery_preserves_legacy_rooms(tmp_path):
    scenes = tmp_path / "scenes"
    for i in (1, 11):
        (scenes / f"kitchen_{i:02}").mkdir(parents=True)
    with pytest.raises(ValueError, match="No station"):
        appliances.rooms(tmp_path)
    for i in range(2, 11):
        (scenes / f"kitchen_{i:02}").mkdir()
        assert appliances.rooms(tmp_path) == [
            f"kitchen_{n:02}" for n in range(2, i + 1)
        ]


def test_chiller_without_freezer_has_no_freezer_check():
    fn = {
        "oven": "door",
        "tap": "valve",
        "oven_dial": "dial",
        "dials": [],
        "cold": ["chiller"],
    }
    records = [
        {
            "cold": [temp, -18],
            "state": {"door": 0, "valve": 0, "dial": 0},
            "watts": [],
            "oven": [22, 22],
            "liquid": [0] * 4,
            "stock": {"milk": 4.1},
            "joints": 20,
            "sensors": {"thermal": {"valid_pixels": 1}, "audio": {"available": True}},
        }
        for temp in (4, 4, 4, 5, 4.8)
    ]
    checks = appliances.assess(fn, {"burners": []}, records)
    assert checks["cold_recovery"] and "freezer_recovery" not in checks
    fn["freezer"] = ["chest"]
    assert not appliances.assess(fn, {"burners": []}, records)["freezer_recovery"]


def test_batch_calibration_and_measurements_stay_separate(tmp_path, batch):
    options = {
        "instruction": "goal",
        "reference": None,
        "timing": "offline",
        "timeout": 300,
        "latency_ms": 0,
    }
    workspace.prepare(tmp_path, batch, [], options)
    public = (tmp_path / "TASK.md").read_text()
    assert "Initial odometry frame" in public
    assert str(batch["heading_rad"]) in public
    assert all(k not in public for k in ("Jet0", "tail_01", "cube_02", "rear_pass"))
    env = SimpleNamespace(joints=[], state=lambda: {"joint_positions": []})

    def measure(env):
        return {"pieces": {p["id"]: p["kind"] for p in batch["portions"]}}

    episode = Episode(env, None, tmp_path, batch, options, measure)
    reply = episode.call("read", "get_robot_state", {})
    assert "pieces" not in reply
    assert episode.rows[0]["pieces"] == {"tail_01": "shrimp", "cube_02": "tofu"}


@pytest.mark.parametrize("defect", ["identity", "cold", None])
def test_reset_cannot_certify_a_batch_fixture(tmp_path, monkeypatch, batch, defect):
    camera = SimpleNamespace(capture=lambda *args: {}, close=lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "robokitchen.backends.isaacsim.robot_camera",
        SimpleNamespace(RobotCamera=lambda *args: camera),
    )
    monkeypatch.setitem(
        sys.modules,
        "robokitchen.renderers.audio.microphone",
        SimpleNamespace(Microphone=object),
    )
    env = SimpleNamespace(
        joints=[{}] * 20,
        state=lambda: {"joint_positions": [0] * 20},
        step=lambda n: None,
    )
    checks = {key: key != defect for key in ("identity", "cold")}
    judge = SimpleNamespace(
        measure=lambda env: {},
        score=lambda spec, rows: {"success": False, "checks": checks},
    )
    monkeypatch.setattr(probe, "catalog", lambda: {"meal": batch})
    monkeypatch.setattr(probe, "load_evaluator", lambda name: judge)
    monkeypatch.setattr(probe, "setup", lambda *args: env)
    probe.run(None, tmp_path, ["meal"], positive=True)
    stationary = json.loads((tmp_path / "meal/stationary.json").read_text())
    assert stationary["ok"] == (defect is None)
    result = json.loads((tmp_path / "resets.json").read_text())["meal"]
    assert not result["ok"]
    if defect is None:
        assert not result["fixture"]["success"]
        assert "unavailable" in result["fixture"]["mode"]


def test_guarded_appliances_recycles_kit_and_preserves_room_results(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from robokitchen.backends.isaacsim import launch

    monkeypatch.setenv("ROBOKITCHEN_ASSETS", str(tmp_path))
    expected = [f"kitchen_{n:02d}" for n in range(2, 11)]
    for name in expected:
        (tmp_path / "scenes" / name).mkdir(parents=True)
    groups = []

    def guarded(args, timeout_s):
        job, dst, marker, opts = args
        assert job == "appliances" and timeout_s == 540
        selected = json.loads(opts)["selected"]
        groups.append(selected)
        for key in selected:
            folder = Path(dst) / key
            folder.mkdir()
            (folder / "checks.json").write_text('{"observations":true}')
        Path(marker).touch()
        return 0

    monkeypatch.setattr(launch, "run", guarded)
    launch.launch("appliances", tmp_path / "checks")
    assert [len(g) for g in groups] == [3, 3, 3]
    assert list(json.loads((tmp_path / "checks/checks.json").read_bytes())) == expected
