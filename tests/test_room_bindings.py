"""Verify the boundary between data-only room bindings and launch code."""

import json
from copy import deepcopy

import pytest

from robokitchen.harness.suite import check_bindings
from robokitchen.harness.workspace import catalog, prepare


def example(root):
    spec = catalog()["simmer_tofu"]
    loc = (root / spec["scene"]).parent
    loc.mkdir(parents=True)
    fn = {
        "parking": {"hob": [*spec["parking_m"][:2], spec["heading_rad"]]},
        "stations": {"prep": [0, 0, 1], "serve": [0.26, 0, 1]},
        "kind": "gas",
        "vessels": {"Steamer0": {}},
        "dials": ["valve0"],
    }
    interaction = {
        "joints": [{"joint": "/World/valve0/pivot"}],
        "burners": [{"watts": 3600, "vessel": "/World/Steamer0"}],
    }
    asset = root / "assets/portions/tofu"
    asset.mkdir(parents=True)
    (asset / "model.usdc").touch()
    props = dict(
        water=0.82,
        grams=15,
        height_m=0.012,
        cp_J_gK=3,
        contact_W_K=1,
        internal_W_K=1,
        soft_Ks=700,
        brown_Ks=300,
    )
    (asset / "properties.json").write_text(json.dumps(props))
    (loc / "function.json").write_text(json.dumps(fn))
    (loc / "interaction.json").write_text(json.dumps(interaction))
    return spec


@pytest.mark.parametrize("defect", ["dial", "pan", "power", "parking", "profile"])
def test_binding_rejects_bad_pair(tmp_path, defect):
    spec = example(tmp_path)
    specs = {"simmer_tofu": spec}
    assert check_bindings(tmp_path, specs) == 1
    if defect == "dial":
        spec["watch"].append("missing")
    if defect == "pan":
        spec["goal"]["pan"] = "Steamer1"
    if defect == "power":
        spec["goal"]["full_W"] *= 2
    if defect == "parking":
        spec["parking_m"][0] += 0.2
    if defect == "profile":
        (tmp_path / "assets/portions/tofu/model.usdc").unlink()
    with pytest.raises(ValueError):
        check_bindings(tmp_path, specs)


def test_target_frame_has_no_private_state(tmp_path):
    spec = deepcopy(catalog()["simmer_tofu"])
    root = tmp_path / "episode"
    root.mkdir()
    prepare(
        root,
        spec,
        [],
        dict(instruction="goal", reference=None, timing="realtime", timeout=300),
    )
    text = (root / "TASK.md").read_text()
    assert "Initial odometry frame" in text and str(spec["heading_rad"]) in text
    assert all(
        k not in text for k in (spec["goal"]["dial"], "full_W", "soft_Ks", "idle")
    )
