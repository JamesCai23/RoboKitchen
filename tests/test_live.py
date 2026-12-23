"""Exercise live scene composition and the pose-to-effects boundary without Kit."""

import numpy as np
import pytest
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation

from robokitchen.data import asset_path
from robokitchen.scenes.kitchen.live import LiveKitchen, pose


@pytest.fixture
def kitchen():
    stage = Usd.Stage.Open(str(asset_path("scenes/kitchen_01/scene.usda")))
    stage.SetEditTarget(stage.GetSessionLayer())
    return stage


def test_stock_and_empty_pans(kitchen):
    world = kitchen.GetPrimAtPath("/World")
    active = {p.GetName(): p for p in world.GetChildren()}
    assert not any(k.startswith("bite_") for k in active)
    assert len([k for k in active if k.startswith("ribeye_")]) == 3
    for name in [
        "glass_slider",
        "oil",
        "kettle",
        "knife",
        "spatula",
        "pepper",
        "jam",
        "skillet",
        "wok",
        "crisper_0",
        "crisper_1",
        "ribeye_0",
        "gelato_0",
    ]:
        body = active[name]
        assert body.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not body.GetAttribute("physics:kinematicEnabled").Get()
        assert any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(body))
    for name in ["glass_slider", "crisper_0", "crisper_1"]:
        assert active[name].GetChild("slide").IsA(UsdPhysics.PrismaticJoint)
    replay = Usd.Stage.Open(str(asset_path("scenes/kitchen_01/pi1/playback.usdc")))
    assert not replay.GetPrimAtPath("/World/glass_slider")


def test_heat_and_flow_require_physical_motion(kitchen):
    live = LiveKitchen(kitchen)
    locations = {
        name: pose(kitchen.GetPrimAtPath("/World/" + name))
        for name in [*live.rest, *live.pans, "faucet"]
    }

    def tick(count):
        for _ in range(count):
            live.update(locations.__getitem__, 1 / 60)

    # A blocked joint has a target, but its measured angle stays at rest.
    live.set("dial_0", 1)
    live.set("tap", 1)
    live.set("drain", 0)
    tick(5)
    assert live.stats["burners_W"] == [0] * 4 and live.stats["supplied_ml"] == 0
    for name, axis in [("dial_0", "y"), ("tap", "x")]:
        pos, rot = locations[name]
        locations[name] = (
            pos,
            rot
            @ Rotation.from_euler(axis, live.valves[name][1], degrees=True).as_matrix(),
        )
    tick(48)
    state = live.stats
    assert state["burners_W"][0] > 1800 and state["burners_W"][1:] == [0] * 3
    assert state["pans_C"]["skillet"] > state["pans_C"]["wok"]
    assert state["volume_ml"] > 0 and state["drained_ml"] == 0
    assert np.isclose(state["residual_ml"], 0, atol=0.01)
    live.set("drain", 1)
    for k in ("tap", "dial_0"):
        locations[k] = (locations[k][0], live.rest[k])
    tick(40)
    assert live.stats["drained_ml"] > 0 and live.stats["flow_ml_s"] == 0
    assert live.stats["burners_W"] == [0] * 4
    assert not kitchen.GetRootLayer().dirty
